use super::*;

/// `OPUS_BAD_ARG`, `OPUS_BUFFER_TOO_SMALL`, `OPUS_INVALID_PACKET`.
const BAD_ARG: Error = Error(-1);
const BUFFER_TOO_SMALL: Error = Error(-2);
const INVALID_PACKET: Error = Error(-4);

#[test]
fn decoders_are_made_for_opus_rates_and_one_or_two_channels() {
    for rate in [8_000, 12_000, 16_000, 24_000, 48_000] {
        for channels in [1, 2] {
            assert_eq!(
                Decoder::new(rate, channels).map(|d| d.channels()),
                Ok(channels)
            );
        }
    }
    for (rate, channels) in [(44_100, 2), (0, 1), (48_000, 0), (48_000, 3)] {
        assert_eq!(
            Decoder::new(rate, channels).err(),
            Some(BAD_ARG),
            "{rate} Hz, {channels}"
        );
    }
}

#[test]
fn packets_decode_to_their_frames_or_an_error() {
    // A table-of-contents byte alone: one empty 20 ms CELT fullband stereo frame, which is silence.
    let silence = [0xfc];
    for (rate, frames) in [(48_000, 960), (16_000, 320)] {
        let mut d = Decoder::new(rate, 2).unwrap();
        let mut pcm = vec![1.0f32; 2 * 960 + 2];
        assert_eq!(d.decode(&silence, 960, &mut pcm), Ok(frames));
        assert!(pcm[..2 * frames].iter().all(|&s| s == 0.0));
        // No more than the frames decoded is written.
        assert!(pcm[2 * frames..].iter().all(|&s| s == 1.0));
        // Room for fewer frames than the packet holds, by the count or by the output's length.
        assert_eq!(
            d.decode(&silence, frames - 1, &mut pcm),
            Err(BUFFER_TOO_SMALL)
        );
        assert_eq!(
            d.decode(&silence, 960, &mut pcm[..2 * frames - 1]),
            Err(BUFFER_TOO_SMALL)
        );
        assert_eq!(d.decode(&silence, 960, &mut []), Err(BAD_ARG));
        // Code 3 (a frame count follows) without its count, then with a count of zero.
        assert_eq!(d.decode(&[0xff], 960, &mut pcm), Err(INVALID_PACKET));
        assert_eq!(d.decode(&[0xff, 0x00], 960, &mut pcm), Err(INVALID_PACKET));
        assert_eq!(d.reset_state(), Ok(()));
        pcm.fill(1.0);
        assert_eq!(d.decode(&silence, 960, &mut pcm), Ok(frames));
        assert!(pcm[..2 * frames].iter().all(|&s| s == 0.0));
    }
}

#[cfg(all(target_arch = "x86_64", target_env = "msvc"))]
#[test]
fn runtime_arch_matches_host_features() {
    unsafe extern "C" {
        fn opus_select_arch() -> c_int;
    }
    // SAFETY: the reference CPU probe takes no arguments or decoder state.
    let arch = unsafe { opus_select_arch() };
    let sse41 = is_x86_feature_detected!("sse4.1");
    assert_eq!(arch >= 3, sse41);
    assert_eq!(
        arch == 4,
        sse41 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    );
}

// Exercise entropy decoding, prediction and synthesis with the reference encoder.
fn packets(channels: usize) -> Vec<Vec<u8>> {
    encode_packets(channels, None)
}

fn encode_packets(channels: usize, bandwidth: Option<c_int>) -> Vec<Vec<u8>> {
    unsafe extern "C" {
        fn opus_encoder_create(
            rate: c_int,
            channels: c_int,
            application: c_int,
            error: *mut c_int,
        ) -> *mut c_void;
        fn opus_encoder_ctl(st: *mut c_void, request: c_int, ...) -> c_int;
        fn opus_encode(
            st: *mut c_void,
            pcm: *const i16,
            frames: c_int,
            data: *mut u8,
            len: c_int,
        ) -> c_int;
        fn opus_encoder_destroy(st: *mut c_void);
    }
    let mut error = 0;
    // OPUS_APPLICATION_VOIP (SILK) or RESTRICTED_LOWDELAY (CELT).
    let (application, bitrate) = if channels == 1 {
        (2048, 12000)
    } else {
        (2051, 96000)
    };
    // SAFETY: supported arguments, writable status and a live encoder until destroy.
    let st = unsafe { opus_encoder_create(48000, channels as i32, application, &mut error) };
    assert!(!st.is_null() && error == 0);
    // SAFETY: OPUS_SET_BITRATE_REQUEST takes one int.
    assert_eq!(unsafe { opus_encoder_ctl(st, 4002, bitrate) }, 0);
    if let Some(bandwidth) = bandwidth {
        // SAFETY: OPUS_SET_BANDWIDTH_REQUEST takes one int.
        assert_eq!(unsafe { opus_encoder_ctl(st, 4008, bandwidth) }, 0);
    }
    let mut corpus = Vec::new();
    let mut seed = 17_u32;
    for frame in 0..100 {
        let mut packet = vec![0; 1500];
        let mut samples = vec![0i16; channels * 960];
        for (i, v) in samples.iter_mut().enumerate() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let t = (frame * 960 + i / channels) as f64;
            let tone = (t * (0.023 + (i % channels) as f64 * 0.012)).sin();
            *v = (tone * 12000.0) as i16 + ((seed as i32 >> 16) / 16) as i16;
        }
        // SAFETY: 960 interleaved frames and the advertised packet capacity.
        let len = unsafe {
            opus_encode(
                st,
                samples.as_ptr(),
                960,
                packet.as_mut_ptr(),
                packet.len() as i32,
            )
        };
        assert!(len > 0);
        packet.truncate(len as usize);
        let config = packet[0] >> 3;
        assert!(
            if channels == 1 {
                config < 12
            } else {
                config >= 16
            },
            "config {config}"
        );
        corpus.push(packet);
    }
    // SAFETY: the encoder is no longer used.
    unsafe { opus_encoder_destroy(st) };
    corpus
}

#[test]
fn audio_dispatch_requires_both_features_and_respects_opt_out() {
    assert!(audio_avx2(None, true, true));
    assert!(!audio_avx2(Some("1"), true, false));
    assert!(!audio_avx2(Some("1"), false, true));
    for off in ["0", "no", " OFF ", "false"] {
        assert!(!audio_avx2(Some(off), true, true));
    }
}

#[test]
fn dispatched_silk_and_celt_are_bit_exact() {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        return;
    }
    // Force both SILK 3x conversions (8 -> 24 and 16 -> 48 kHz)
    // in addition to the encoder's automatic bandwidth selection.
    for (channels, bandwidth) in [(1, None), (2, None), (1, Some(1101)), (1, Some(1103))] {
        let corpus = encode_packets(channels, bandwidth);
        if let Some(bandwidth) = bandwidth {
            assert!(corpus.iter().all(|p| c_int::from(p[0] >> 5) == bandwidth - 1101));
        }
        for rate in [8000, 12000, 16000, 24000, 48000] {
            let frames = rate as usize / 50;
            let mut reference = Decoder::new(rate, channels).unwrap();
            let mut fast = Decoder::new(rate, channels).unwrap();
            let mut a = vec![0.0; channels * frames];
            let mut b = a.clone();
            for (i, packet) in corpus.iter().enumerate() {
                TEST_AVX2.set(Some(false));
                let base = reference.decode(packet, frames, &mut a);
                TEST_AVX2.set(Some(true));
                let candidate = fast.decode(packet, frames, &mut b);
                TEST_AVX2.set(None);
                assert_eq!(base, Ok(frames));
                assert_eq!(candidate, base);
                assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{channels}ch {rate} Hz packet {i}");
            }
        }
    }
}

#[test]
fn corrupt_and_truncated_packets_respect_output_bounds() {
    let mut decoder = Decoder::new(48000, 2).unwrap();
    let mut pcm = [0.0; 1922];
    for mut packet in packets(2)
        .into_iter()
        .take(8)
        .chain(packets(1).into_iter().take(8))
    {
        for i in 0..packet.len() {
            packet[i] ^= 0xff;
            pcm[1920..].fill(17.0);
            if let Ok(n) = decoder.decode(&packet[..=i], 960, &mut pcm) {
                assert!(n <= 960 && pcm[..2 * n].iter().all(|x| x.is_finite()));
            }
            assert_eq!(pcm[1920..], [17.0; 2]);
            packet[i] ^= 0xff;
        }
    }
}

#[test]
fn reset_reproduces_silk_and_celt_pcm() {
    for channels in [1, 2] {
        let corpus = packets(channels);
        let mut decoder = Decoder::new(48000, channels).unwrap();
        let mut pcm = vec![0.0; channels * 960];
        let mut reference = Vec::new();
        for packet in &corpus {
            assert_eq!(decoder.decode(packet, 960, &mut pcm), Ok(960));
            reference.extend_from_slice(&pcm);
        }
        assert!(reference.iter().any(|v| v.abs() > 0.01));
        decoder.reset_state().unwrap();
        for (packet, expected) in corpus.iter().zip(reference.chunks_exact(pcm.len())) {
            assert_eq!(decoder.decode(packet, 960, &mut pcm), Ok(960));
            assert_eq!(pcm, expected);
        }
    }
}

#[test]
fn encoder_produces_exact_200_byte_10ms_cbr_frames_and_roundtrips() {
    const RATE: u32 = 48_000;
    const FRAME_SIZE: usize = 480;
    for channels in [1usize, 2] {
        let mut enc = Encoder::new(RATE, channels, Application::Audio).unwrap();
        assert_eq!(enc.channels(), channels);
        enc.set_bitrate(160_000).unwrap();
        enc.set_vbr(false).unwrap();
        enc.set_complexity(5).unwrap();
        let mut dec = Decoder::new(RATE, channels).unwrap();
        let mut pcm = vec![0.0f32; FRAME_SIZE * channels];
        let mut decoded = vec![0.0f32; FRAME_SIZE * channels];
        let mut out = [0u8; 256];
        let mut max_peak = 0.0f32;
        for frame in 0..20 {
            for i in 0..FRAME_SIZE {
                let t = (frame * FRAME_SIZE + i) as f32 / RATE as f32;
                let s = 0.35 * (std::f32::consts::TAU * 440.0 * t).sin();
                for ch in 0..channels {
                    pcm[i * channels + ch] = s;
                }
            }
            let len = enc.encode_float(&pcm, FRAME_SIZE, &mut out).unwrap();
            assert_eq!(len, 200, "channels={channels} frame={frame}");
            let n = dec.decode(&out[..len], FRAME_SIZE, &mut decoded).unwrap();
            assert_eq!(n, FRAME_SIZE);
            assert!(decoded.iter().all(|v| v.is_finite()));
            if frame >= 5 {
                let peak = decoded.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                max_peak = max_peak.max(peak);
            }
        }
        assert!(max_peak > 0.1, "channels={channels} peak={max_peak}");
    }
    let mut enc = Encoder::new(RATE, 2, Application::Audio).unwrap();
    let mut out = [0u8; 256];
    assert_eq!(enc.encode_float(&[0.0; 10], 480, &mut out), Err(BAD_ARG));
    assert_eq!(enc.encode_float(&[0.0; 960], 480, &mut []), Err(BAD_ARG));
    enc.reset_state().unwrap();
}
