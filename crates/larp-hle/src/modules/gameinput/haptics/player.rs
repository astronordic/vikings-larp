use super::{
    BACKLOG, BAND, BLUETOOTH_STREAMING, BT_BLOCK, BT_SPEAKER, BT_SPEAKER_BITRATE,
    BT_SPEAKER_FRAME_MAX, BT_SPEAKER_FRAMES, BT_SPEAKER_TAIL, GAIN, Hum, LOG, RATE, ROUTED,
    SPEAKER, SPEAKER_GAIN, STOPPING, SpeakerResampler, bluetooth_samples, clear_rings,
    interleave, lock, lock_speaker, motors, set_bt_speaker_live, set_playing,
};
use super::super::band::Band;
use super::super::playstation::{BluetoothHaptics, bluetooth_audio_report, haptics_report};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::PROPERTYKEY;
use windows::Win32::Media::Audio::{
    AUDCLNT_SHAREMODE_SHARED, DEVICE_STATE_ACTIVE, IAudioClient, IAudioRenderClient, IMMDevice,
    IMMDeviceEnumerator, MMDeviceEnumerator, eRender,
};
use windows::Win32::System::Com::StructuredStorage::PropVariantClear;
use windows::Win32::System::Com::{
    CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
    STGM_READ,
};
use windows::Win32::System::Variant::VT_LPWSTR;
use windows::core::GUID;

/// `PKEY_Device_FriendlyName`.
const FRIENDLY_NAME: PROPERTYKEY = PROPERTYKEY {
    fmtid: GUID::from_u128(0xa45c254e_df1c_4efd_8020_67d146a850e0),
    pid: 14,
};
/// Buffer asked of WASAPI and how full we keep it (100 ns units / frames).
const BUFFER_HNS: i64 = 400_000;
const TARGET_FRAMES: u32 = RATE / 1000 * 25;
/// `WAVE_FORMAT_IEEE_FLOAT` and `WAVE_FORMAT_EXTENSIBLE`.
const FLOAT_TAG: u16 = 3;
const EXTENSIBLE_TAG: u16 = 0xfffe;
/// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT`.
const FLOAT_SUBTYPE: GUID = GUID::from_u128(0x00000003_0000_0010_8000_00aa00389b71);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AudioTransport {
    None,
    Usb,
    Bluetooth,
}

pub(super) fn select_audio_transport(
    hid_bt: Option<bool>,
    usb_endpoint_found: bool,
    bt_available: bool,
) -> AudioTransport {
    match hid_bt {
        Some(true) if bt_available => AudioTransport::Bluetooth,
        Some(true) => AudioTransport::None,
        Some(false) if usb_endpoint_found => AudioTransport::Usb,
        Some(false) => AudioTransport::None,
        None if usb_endpoint_found => AudioTransport::Usb,
        None if bt_available => AudioTransport::Bluetooth,
        None => AudioTransport::None,
    }
}

pub fn run() {
    // SAFETY: COM on this thread of ours.
    if let Err(e) = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.ok() {
        tracing::warn!(error = %e, "haptics: no COM; not played");
        return;
    }
    let mut announced = false;
    while !STOPPING.load(Ordering::Acquire) {
        let before_probe = super::wake_seq();
        let hid_bt = super::super::playstation::dualsense_transport();
        // SAFETY: COM calls with parameters built here (skipped while BT owns the pad).
        let usb = if hid_bt == Some(true) {
            Ok(None)
        } else {
            unsafe { find() }
        };
        match usb {
            Ok(Some((device, name))) => {
                announced = false;
                // SAFETY: as above.
                let played = unsafe { play(&device, &name) };
                set_playing(false);
                if let Err(e) = played
                    && !STOPPING.load(Ordering::Acquire)
                {
                    tracing::warn!(error = %e, "haptics: playback stopped; looking for the controller again");
                }
            }
            Ok(None) => {
                let bt_link = if hid_bt == Some(false) {
                    None
                } else {
                    BluetoothHaptics::open()
                };
                match select_audio_transport(hid_bt, false, bt_link.is_some()) {
                    AudioTransport::Bluetooth => {
                        if let Some(link) = bt_link {
                            announced = false;
                            play_bluetooth(&link);
                        }
                    }
                    AudioTransport::None if !announced => {
                        if hid_bt == Some(true) {
                            tracing::warn!(
                                "haptics: Bluetooth DualSense open but could not open HID write handle; retrying"
                            );
                        } else if hid_bt == Some(false) {
                            tracing::warn!(
                                "haptics: wired DualSense connected without a 4-channel USB audio endpoint yet; retrying"
                            );
                        } else {
                            tracing::warn!(
                                "haptics: no 4-channel DualSense audio endpoint and no Bluetooth DualSense; looking again every few seconds"
                            );
                        }
                        announced = true;
                    }
                    _ => {}
                }
            }
            Err(e) => tracing::warn!(error = %e, "haptics: could not list audio endpoints"),
        }
        clear_rings();
        if STOPPING.load(Ordering::Acquire) {
            break;
        }
        super::wait_for_retry(before_probe, Duration::from_secs(3));
    }
}

/// Whether an endpoint name is the controller's.
pub(super) fn is_dualsense(name: &str) -> bool {
    name.contains("DualSense") || name.contains("Wireless Controller")
}

/// Picks the first matching DualSense candidate whose probed channel count
/// is 4, skipping non-DualSense endpoints and any candidate whose probe
/// fails (e.g. a stale or asleep Bluetooth "Wireless Controller" endpoint).
pub(super) fn select_endpoint<D, E, I, F>(candidates: I, mut probe_channels: F) -> Option<(D, String)>
where
    I: IntoIterator<Item = (D, String)>,
    F: FnMut(&D, &str) -> Result<u16, E>,
    E: std::fmt::Display,
{
    for (device, name) in candidates {
        if !is_dualsense(&name) {
            continue;
        }
        match probe_channels(&device, &name) {
            Ok(4) => return Some((device, name)),
            Ok(channels) => {
                tracing::debug!(name, channels, "haptics: skipping non-4-channel controller endpoint");
            }
            Err(error) => {
                tracing::debug!(name, %error, "haptics: skipping unavailable controller endpoint");
            }
        }
    }
    None
}

/// The controller's endpoint: a render endpoint by its name, with 4 channels.
unsafe fn find() -> windows::core::Result<Option<(IMMDevice, String)>> {
    // SAFETY: COM calls with parameters built here; the property and the
    // mix format are read, then freed.
    unsafe {
        let devices: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
        let list = devices.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE)?;
        let count = list.GetCount()?;
        let mut candidates = Vec::with_capacity(count as usize);
        for i in 0..count {
            let Ok(device) = list.Item(i) else {
                continue;
            };
            let Ok(store) = device.OpenPropertyStore(STGM_READ) else {
                continue;
            };
            let Ok(mut value) = store.GetValue(&FRIENDLY_NAME) else {
                continue;
            };
            let inner = &value.Anonymous.Anonymous;
            let name = if inner.vt == VT_LPWSTR && !inner.Anonymous.pwszVal.is_null() {
                inner.Anonymous.pwszVal.to_string().unwrap_or_default()
            } else {
                String::new()
            };
            let _ = PropVariantClear(&mut value);
            candidates.push((device, name));
        }
        Ok(select_endpoint(candidates, |device, _| {
            let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
            let format = client.GetMixFormat()?;
            if format.is_null() {
                return Ok(0);
            }
            let channels = (*format).nChannels;
            CoTaskMemFree(Some(format as *const _));
            Ok::<u16, windows::core::Error>(channels)
        }))
    }
}

unsafe fn play(device: &IMMDevice, name: &str) -> windows::core::Result<()> {
    // SAFETY: COM calls with parameters built here; the render buffer is
    // written only between `GetBuffer` and `ReleaseBuffer`.
    unsafe {
        let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
        let format = client.GetMixFormat()?;
        if format.is_null() {
            tracing::warn!(name, "haptics: controller returned null mix format; retrying");
            return Ok(());
        }
        let f = *format;
        let float = f.wFormatTag == FLOAT_TAG
            || (f.wFormatTag == EXTENSIBLE_TAG && f.cbSize >= 22 && {
                // WAVEFORMATEXTENSIBLE: SubFormat after the 18-byte header and 6 more bytes.
                let sub = (format as *const u8)
                    .add(24)
                    .cast::<GUID>()
                    .read_unaligned();
                sub == FLOAT_SUBTYPE
            });
        let channels = usize::from(f.nChannels);
        let rate = f.nSamplesPerSec;
        let bits = f.wBitsPerSample;
        let result =
            client.Initialize(AUDCLNT_SHAREMODE_SHARED, 0, BUFFER_HNS, 0, format, None);
        CoTaskMemFree(Some(format as *const _));
        result?;
        if !(float && bits == 32 || !float && bits == 16) {
            tracing::warn!(
                bits,
                float,
                "haptics: the controller's mix format is not 32-bit float or 16-bit; not played"
            );
            return Ok(());
        }
        if rate != RATE {
            tracing::warn!(
                rate,
                "haptics: the controller's rate is not 48 kHz; haptics will play off pitch"
            );
        }
        let size = client.GetBufferSize()?;
        let render: IAudioRenderClient = client.GetService()?;
        let mut applied = super::super::Feedback::current();
        if applied.enabled() {
            client.Start()?;
            set_playing(true);
        }
        tracing::info!(
            name,
            channels,
            rate,
            bits,
            buffer = size,
            "haptics: playing on the controller's channels 3 and 4, its speaker on 1 and 2"
        );
        let target = TARGET_FRAMES.min(size);
        let mut frames = vec![[0f32; 2]; size as usize];
        let mut speaker_frames = vec![[0f32; 2]; size as usize];
        let mut mixed = vec![0f32; size as usize * channels];
        let mut hum = Hum::default();
        let mut band = Band::new();
        let mut logged = Instant::now();
        let (mut played, mut starved) = (0u64, 0u64);
        let mut usb_polls = 0u32;
        while !STOPPING.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(3));
            if STOPPING.load(Ordering::Acquire) {
                break;
            }
            usb_polls = usb_polls.wrapping_add(1);
            if usb_polls % 16 == 0
                && super::super::playstation::dualsense_transport() == Some(true)
            {
                tracing::info!(
                    "haptics: DualSense switched to Bluetooth; leaving USB audio endpoint"
                );
                break;
            }
            let now = super::super::Feedback::current();
            if now != applied {
                if applied.enabled() {
                    set_playing(false);
                    let _ = client.Stop();
                    let _ = client.Reset();
                }
                if now.enabled() {
                    client.Start()?;
                    set_playing(true);
                }
                applied = now;
            }
            if !applied.enabled() {
                continue;
            }
            let padding = client.GetCurrentPadding()?;
            if padding >= target {
                continue;
            }
            let want = (target - padding) as usize;
            let reset = LOG.load(Ordering::Relaxed) && logged.elapsed() >= Duration::from_secs(5);
            let (got_haptics, stats) = {
                let mut guard = lock();
                let Some(ring) = guard.as_mut() else {
                    return Ok(());
                };
                ring.trim(BACKLOG);
                let got = ring.pop_into(&mut frames[..want]);
                let stats = (ring.frames, ring.dropped, ring.peak);
                if reset {
                    ring.frames = 0;
                    ring.dropped = 0;
                    ring.peak = 0.0;
                }
                (got, stats)
            };
            let speaker_enabled = SPEAKER.load(Ordering::Relaxed);
            let (got_speaker, speaker_peak) = if speaker_enabled {
                let mut guard = lock_speaker();
                let Some(ring) = guard.as_mut() else {
                    return Ok(());
                };
                ring.trim(BACKLOG);
                let got = ring.pop_into(&mut speaker_frames[..want]);
                let peak = ring.peak;
                if reset {
                    ring.frames = 0;
                    ring.dropped = 0;
                    ring.peak = 0.0;
                }
                (got, peak)
            } else {
                if let Some(ring) = lock_speaker().as_mut() {
                    ring.clear();
                }
                (0, 0.0)
            };
            let motors = motors();
            let humming = motors != (0.0, 0.0);
            let got = got_haptics.max(got_speaker).max(if humming { want } else { 0 });
            // Nothing to play: let the endpoint run dry (it plays silence)
            // rather than add latency ahead of the next haptic sound.
            if got > 0 {
                let data = render.GetBuffer(got as u32)?;
                let mut gain = f32::from_bits(GAIN.load(Ordering::Relaxed));
                let speaker_gain = if SPEAKER.load(Ordering::Relaxed) {
                    f32::from_bits(SPEAKER_GAIN.load(Ordering::Relaxed))
                } else {
                    0.0
                };
                frames[got_haptics..got].fill([0.0; 2]);
                hum.add(&mut frames[..got], motors, 1.0 / gain);
                if BAND.load(Ordering::Relaxed) {
                    for frame in &mut frames[..got] {
                        *frame = band.push([frame[0] * gain, frame[1] * gain]);
                    }
                    gain = 1.0;
                }
                let out = &mut mixed[..got * channels];
                interleave(
                    &frames[..got],
                    &speaker_frames[..got_speaker],
                    gain,
                    speaker_gain,
                    channels,
                    out,
                );
                if float {
                    std::ptr::copy_nonoverlapping(out.as_ptr(), data.cast::<f32>(), out.len());
                } else {
                    let data = std::slice::from_raw_parts_mut(data.cast::<i16>(), out.len());
                    for (d, &s) in data.iter_mut().zip(out.iter()) {
                        *d = (s * 32767.0) as i16;
                    }
                }
                render.ReleaseBuffer(got as u32, 0)?;
                played += got as u64;
            } else if padding == 0 {
                starved += 1;
            }
            if LOG.load(Ordering::Relaxed) && logged.elapsed() >= Duration::from_secs(5) {
                let secs = logged.elapsed().as_secs_f32();
                tracing::info!(
                    mixer_frames_per_s = stats.0 as f32 / secs,
                    dropped = stats.1,
                    peak_db = 20.0 * stats.2.max(1e-9).log10(),
                    speaker_peak_db = 20.0 * speaker_peak.max(1e-9).log10(),
                    route6 = ROUTED.swap(0, Ordering::Relaxed),
                    played_per_s = played as f32 / secs,
                    starved,
                    "haptics: levels"
                );
                logged = Instant::now();
                played = 0;
                starved = 0;
            }
        }
        let _ = client.Stop();
        Ok(())
    }
}

fn play_bluetooth(link: &BluetoothHaptics) {
    use windows_sys::Win32::Media::{timeBeginPeriod, timeEndPeriod};

    struct TimerPeriod(u32);
    impl Drop for TimerPeriod {
        fn drop(&mut self) {
            // SAFETY: balances `timeBeginPeriod` called when creating `self`.
            unsafe {
                timeEndPeriod(self.0);
            }
        }
    }

    const PERIOD: Duration = Duration::from_nanos(1_000_000_000 * BT_BLOCK as u64 / RATE as u64);
    const FAILED_MAX: u32 = 20;

    let mut encoder = match larp_opus::Encoder::new(
        RATE,
        1,
        larp_opus::Application::RestrictedLowDelay,
    ) {
        Ok(mut enc) => {
            if let Err(err) = enc
                .set_bitrate(BT_SPEAKER_BITRATE)
                .and_then(|()| enc.set_vbr(false))
            {
                tracing::warn!(
                    ?err,
                    "haptics: failed to configure Bluetooth Opus speaker encoder; continuing with haptics only"
                );
                None
            } else {
                Some(enc)
            }
        }
        Err(err) => {
            tracing::warn!(
                ?err,
                "haptics: failed to initialize Bluetooth Opus speaker encoder; continuing with haptics only"
            );
            None
        }
    };

    // SAFETY: balanced by `_timer` drop.
    let _timer = {
        unsafe {
            timeBeginPeriod(1);
        }
        TimerPeriod(1)
    };

    let mut band = Band::new();
    let mut hum = Hum::default();
    let mut resampler = SpeakerResampler::default();
    let mut frames = [[0f32; 2]; BT_BLOCK];
    let mut speaker_frames = [[0f32; 2]; BT_BLOCK];
    let mut speaker_mono = [0f32; BT_BLOCK];
    let mut speaker_480 = [0f32; BT_SPEAKER_FRAMES];
    let mut opus_buf = [0u8; 256];
    let (mut counter, mut failed, mut ticks) = (0u8, 0u32, 0u32);
    let mut flowing = false;
    let mut speaker_flowing = false;
    let mut speaker_tail = 0u32;
    let mut speaker_idle_reset = true;
    let mut logged = Instant::now();
    let (mut log_ticks, mut log_audio_pkts, mut log_failed) = (0u64, 0u64, 0u64);
    let initial_enabled = super::super::Feedback::current().enabled();
    let initial_want_speaker = encoder.is_some()
        && initial_enabled
        && SPEAKER.load(Ordering::Relaxed)
        && BT_SPEAKER.load(Ordering::Relaxed)
        && !link.headphones();
    BLUETOOTH_STREAMING.store(initial_enabled, Ordering::Release);
    set_bt_speaker_live(initial_want_speaker);
    // Give the BT reader thread a brief window to send the `0x31` haptics-mode
    // and speaker-routing report before the first `0x32`/`0x35` stream packet.
    std::thread::sleep(Duration::from_millis(20));

    let mut next = Instant::now();
    if encoder.is_some() && SPEAKER.load(Ordering::Relaxed) && BT_SPEAKER.load(Ordering::Relaxed)
    {
        tracing::info!(
            "haptics: playing on the Bluetooth DualSense's actuators (0x32) and speaker (0x35)"
        );
    } else {
        tracing::info!(
            "haptics: playing on the Bluetooth DualSense's actuators (report 0x32)"
        );
    }
    while failed < FAILED_MAX && !STOPPING.load(Ordering::Acquire) {
        let now = Instant::now();
        if next > now {
            let rem = next - now;
            if rem > Duration::from_millis(1) {
                std::thread::sleep(rem - Duration::from_millis(1));
            }
            while Instant::now() < next {
                std::hint::spin_loop();
            }
        } else if now - next > PERIOD * 4 {
            next = now;
        }
        next += PERIOD;
        ticks = ticks.wrapping_add(1);
        log_ticks += 1;
        if ticks % 10 == 0
            && (!link.connected()
                || super::super::playstation::dualsense_transport() == Some(false))
        {
            break;
        }
        let enabled = super::super::Feedback::current().enabled();
        BLUETOOTH_STREAMING.store(enabled, Ordering::Release);
        let headphones = link.headphones();
        let want_speaker = encoder.is_some()
            && enabled
            && SPEAKER.load(Ordering::Relaxed)
            && BT_SPEAKER.load(Ordering::Relaxed)
            && !headphones;
        set_bt_speaker_live(want_speaker);
        if !enabled {
            clear_rings();
            speaker_flowing = false;
            speaker_tail = 0;
            continue;
        }
        let got = {
            let mut guard = lock();
            let Some(ring) = guard.as_mut() else {
                break;
            };
            ring.trim(BACKLOG);
            flowing = ring.len >= if flowing { 1 } else { BT_BLOCK * 3 / 2 };
            if flowing { ring.pop_into(&mut frames) } else { 0 }
        };
        frames[got..].fill([0.0; 2]);
        let gain = f32::from_bits(GAIN.load(Ordering::Relaxed));
        hum.add(&mut frames, motors(), 1.0 / gain);
        let samples = bluetooth_samples(&mut band, &frames, gain);

        let reset_log = LOG.load(Ordering::Relaxed) && logged.elapsed() >= Duration::from_secs(5);
        let mut speaker_peak = 0.0f32;
        let mut sent_audio = false;
        let pkt = if want_speaker {
            let got_speaker = {
                let mut guard = lock_speaker();
                let Some(ring) = guard.as_mut() else {
                    break;
                };
                ring.trim(BACKLOG);
                speaker_flowing =
                    ring.len >= if speaker_flowing { 1 } else { BT_BLOCK * 3 / 2 };
                let n = if speaker_flowing {
                    ring.pop_into(&mut speaker_frames)
                } else {
                    0
                };
                speaker_peak = ring.peak;
                if reset_log {
                    ring.frames = 0;
                    ring.dropped = 0;
                    ring.peak = 0.0;
                }
                n
            };
            let encode_audio = if got_speaker > 0 {
                let spk_gain = f32::from_bits(SPEAKER_GAIN.load(Ordering::Relaxed));
                for (dst, src) in speaker_mono[..got_speaker]
                    .iter_mut()
                    .zip(&speaker_frames[..got_speaker])
                {
                    *dst = (src[0] * spk_gain).clamp(-1.0, 1.0);
                }
                speaker_mono[got_speaker..].fill(0.0);
                speaker_tail = BT_SPEAKER_TAIL;
                speaker_idle_reset = false;
                true
            } else if speaker_tail > 0 {
                speaker_tail -= 1;
                speaker_mono.fill(0.0);
                true
            } else {
                if !speaker_idle_reset {
                    resampler.reset();
                    if let Some(enc) = encoder.as_mut() {
                        let _ = enc.reset_state();
                    }
                    speaker_idle_reset = true;
                }
                false
            };
            if encode_audio
                && let Some(enc) = encoder.as_mut()
            {
                resampler.process(&speaker_mono, &mut speaker_480);
                match enc.encode_float(&speaker_480, BT_SPEAKER_FRAMES, &mut opus_buf) {
                    Ok(len @ 1..=BT_SPEAKER_FRAME_MAX) => {
                        sent_audio = true;
                        bluetooth_audio_report(
                            0x35,
                            counter & 0x0F,
                            counter,
                            Some(&samples),
                            &opus_buf[..len],
                            link.length(),
                        )
                    }
                    Ok(_) => haptics_report(counter, &samples, link.length()),
                    Err(err) => {
                        tracing::warn!(
                            ?err,
                            "haptics: Bluetooth Opus encode failed; disabling BT speaker"
                        );
                        encoder = None;
                        set_bt_speaker_live(false);
                        haptics_report(counter, &samples, link.length())
                    }
                }
            } else {
                haptics_report(counter, &samples, link.length())
            }
        } else {
            if let Some(ring) = lock_speaker().as_mut() {
                ring.clear();
                if reset_log {
                    ring.frames = 0;
                    ring.dropped = 0;
                    ring.peak = 0.0;
                }
            }
            speaker_flowing = false;
            speaker_tail = 0;
            if !speaker_idle_reset {
                resampler.reset();
                if let Some(enc) = encoder.as_mut() {
                    let _ = enc.reset_state();
                }
                speaker_idle_reset = true;
            }
            haptics_report(counter, &samples, link.length())
        };
        if sent_audio {
            log_audio_pkts += 1;
        }
        if link.send(&pkt) {
            failed = 0;
        } else {
            failed += 1;
            log_failed += 1;
        }
        counter = counter.wrapping_add(1);
        if reset_log {
            let secs = logged.elapsed().as_secs_f32();
            tracing::info!(
                bt_ticks_per_s = log_ticks as f32 / secs,
                bt_audio_packets_per_s = log_audio_pkts as f32 / secs,
                failed = log_failed,
                speaker_peak_db = 20.0 * speaker_peak.max(1e-9).log10(),
                route6 = ROUTED.swap(0, Ordering::Relaxed),
                headphones,
                "haptics: bluetooth levels"
            );
            logged = Instant::now();
            log_ticks = 0;
            log_audio_pkts = 0;
            log_failed = 0;
        }
    }
    set_bt_speaker_live(false);
    BLUETOOTH_STREAMING.store(false, Ordering::Release);
    if failed >= FAILED_MAX {
        tracing::warn!("haptics: the Bluetooth DualSense stopped taking haptics reports");
    }
}
