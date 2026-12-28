// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
// Performance changes adapted from VODKA v0.7.7 (2b49376), GPL-3.0-or-later.
//! The reference Opus decoder (libopus 1.5.2, Xiph.Org, BSD-3-Clause), built from its source folder by `build.rs`,
//! behind a small safe type with the calls `larp_hle`'s audio decoder makes: made for a rate and a channel count,
//! a packet decoded into interleaved 32-bit floats, its state reset.

use std::ffi::{c_int, c_uchar, c_void};

#[allow(non_camel_case_types)]
type opus_int32 = i32;

unsafe extern "C" {
    fn opus_decoder_create(fs: opus_int32, channels: c_int, error: *mut c_int) -> *mut c_void;
    fn opus_decode_float(
        st: *mut c_void,
        data: *const c_uchar,
        len: opus_int32,
        pcm: *mut f32,
        frame_size: c_int,
        decode_fec: c_int,
    ) -> c_int;
    fn opus_decoder_ctl(st: *mut c_void, request: c_int, ...) -> c_int;
    fn opus_decoder_destroy(st: *mut c_void);

    fn opus_encoder_create(
        fs: opus_int32,
        channels: c_int,
        application: c_int,
        error: *mut c_int,
    ) -> *mut c_void;
    fn opus_encode_float(
        st: *mut c_void,
        pcm: *const f32,
        frame_size: c_int,
        data: *mut c_uchar,
        max_data_bytes: opus_int32,
    ) -> opus_int32;
    fn opus_encoder_ctl(st: *mut c_void, request: c_int, ...) -> c_int;
    fn opus_encoder_destroy(st: *mut c_void);
}

fn audio_avx2(value: Option<&str>, avx2: bool, fma: bool) -> bool {
    avx2 && fma && !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

#[cfg(test)]
thread_local! {
    static TEST_AVX2: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

// SAFETY: private C ABI shared only with the generated baseline decoder
// objects. Rust feature detection includes OS support for saving YMM state.
#[unsafe(no_mangle)]
extern "C" fn larp_opus_use_avx2() -> c_int {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if let Some(enabled) = TEST_AVX2.get() {
        return c_int::from(enabled);
    }
    c_int::from(*ENABLED.get_or_init(|| {
        audio_avx2(
            std::env::var("LARP_OPUS_AVX2_SILK").ok().as_deref(),
            is_x86_feature_detected!("avx2"),
            is_x86_feature_detected!("fma"),
        )
    }))
}

/// `OPUS_SET_BITRATE_REQUEST`.
const SET_BITRATE_REQUEST: c_int = 4002;
/// `OPUS_SET_VBR_REQUEST`.
const SET_VBR_REQUEST: c_int = 4006;
/// `OPUS_SET_COMPLEXITY_REQUEST`.
const SET_COMPLEXITY_REQUEST: c_int = 4010;
/// `OPUS_RESET_STATE`.
const RESET_STATE: c_int = 4028;

/// Opus encoder application mode (`OPUS_APPLICATION_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Application {
    Voip = 2048,
    Audio = 2049,
    RestrictedLowDelay = 2051,
}

/// One stream's encoder.
pub struct Encoder {
    st: *mut c_void,
    channels: usize,
}

// SAFETY: a libopus encoder has no thread affinity; it is used by one thread at a time (`&mut self`).
unsafe impl Send for Encoder {}

impl Encoder {
    /// An encoder of `channels` (1 or 2) at `rate` (8, 12, 16, 24 or 48 kHz).
    pub fn new(rate: u32, channels: usize, application: Application) -> Result<Encoder, Error> {
        let mut error = 0;
        // SAFETY: plain arguments and a writable error code slot.
        let st = unsafe {
            opus_encoder_create(rate as opus_int32, channels as c_int, application as c_int, &mut error)
        };
        if st.is_null() || error != 0 {
            if !st.is_null() {
                // SAFETY: the encoder just created.
                unsafe { opus_encoder_destroy(st) };
            }
            return Err(Error(error));
        }
        Ok(Encoder { st, channels })
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn set_bitrate(&mut self, bps: i32) -> Result<(), Error> {
        // SAFETY: live encoder and `OPUS_SET_BITRATE_REQUEST` takes one `opus_int32`.
        let r = unsafe { opus_encoder_ctl(self.st, SET_BITRATE_REQUEST, bps as opus_int32) };
        if r < 0 { Err(Error(r)) } else { Ok(()) }
    }

    pub fn set_vbr(&mut self, vbr: bool) -> Result<(), Error> {
        // SAFETY: live encoder and `OPUS_SET_VBR_REQUEST` takes one `opus_int32`.
        let r = unsafe { opus_encoder_ctl(self.st, SET_VBR_REQUEST, opus_int32::from(vbr)) };
        if r < 0 { Err(Error(r)) } else { Ok(()) }
    }

    pub fn set_complexity(&mut self, complexity: i32) -> Result<(), Error> {
        // SAFETY: live encoder and `OPUS_SET_COMPLEXITY_REQUEST` takes one `opus_int32`.
        let r = unsafe { opus_encoder_ctl(self.st, SET_COMPLEXITY_REQUEST, complexity as opus_int32) };
        if r < 0 { Err(Error(r)) } else { Ok(()) }
    }

    /// Back to the state of an encoder just made.
    pub fn reset_state(&mut self) -> Result<(), Error> {
        // SAFETY: live encoder and a request without arguments.
        let r = unsafe { opus_encoder_ctl(self.st, RESET_STATE) };
        if r < 0 { Err(Error(r)) } else { Ok(()) }
    }

    /// Encodes `frame_size` frames per channel from interleaved `pcm` into `out`, returning packet byte length.
    pub fn encode_float(
        &mut self,
        pcm: &[f32],
        frame_size: usize,
        out: &mut [u8],
    ) -> Result<usize, Error> {
        let Some(needed) = frame_size.checked_mul(self.channels) else {
            return Err(Error(-1));
        };
        if self.channels == 0 || pcm.len() < needed || out.is_empty() {
            return Err(Error(-1));
        }
        let max_bytes = i32::try_from(out.len()).unwrap_or(i32::MAX);
        // SAFETY: live encoder, validated input slice length for `frame_size * channels`, and writable output buffer.
        let n = unsafe {
            opus_encode_float(
                self.st,
                pcm.as_ptr(),
                frame_size as c_int,
                out.as_mut_ptr(),
                max_bytes,
            )
        };
        if n < 0 { Err(Error(n)) } else { Ok(n as usize) }
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: the encoder this owns.
        unsafe { opus_encoder_destroy(self.st) };
    }
}

/// A libopus error code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub i32);

/// One stream's decoder.
pub struct Decoder {
    st: *mut c_void,
    channels: usize,
}

// SAFETY: a libopus decoder has no thread affinity; it is used by one thread at a time (`&mut self`).
unsafe impl Send for Decoder {}

impl Decoder {
    /// A decoder of `channels` (1 or 2) at `rate` (8, 12, 16, 24 or 48 kHz).
    pub fn new(rate: u32, channels: usize) -> Result<Decoder, Error> {
        let mut error = 0;
        // SAFETY: plain arguments and a place for the error.
        let st = unsafe { opus_decoder_create(rate as opus_int32, channels as c_int, &mut error) };
        if st.is_null() || error != 0 {
            if !st.is_null() {
                // SAFETY: the decoder just made.
                unsafe { opus_decoder_destroy(st) };
            }
            return Err(Error(error));
        }
        Ok(Decoder { st, channels })
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Decodes `packet` into `pcm` (interleaved, room for `max_frames` frames of every channel): the frames
    /// decoded per channel.
    pub fn decode(&mut self, packet: &[u8], max_frames: usize, pcm: &mut [f32]) -> Result<usize, Error> {
        let frames = max_frames.min(pcm.len() / self.channels.max(1));
        // SAFETY: a live decoder; the packet and the output hold what is passed.
        let n = unsafe {
            opus_decode_float(self.st, packet.as_ptr(), packet.len() as opus_int32, pcm.as_mut_ptr(), frames as c_int, 0)
        };
        if n < 0 { Err(Error(n)) } else { Ok(n as usize) }
    }

    /// Back to the state of a decoder just made.
    pub fn reset_state(&mut self) -> Result<(), Error> {
        // SAFETY: a live decoder and a request without arguments.
        let r = unsafe { opus_decoder_ctl(self.st, RESET_STATE) };
        if r < 0 { Err(Error(r)) } else { Ok(()) }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: the decoder this owns.
        unsafe { opus_decoder_destroy(self.st) };
    }
}

#[cfg(test)]
mod tests;
