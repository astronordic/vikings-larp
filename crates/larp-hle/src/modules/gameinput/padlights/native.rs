use std::ptr::{null, null_mut};

use windows_sys::Win32::Devices::HumanInterfaceDevice::{
    HIDD_ATTRIBUTES, HIDP_CAPS, HIDP_STATUS_SUCCESS, HidD_FreePreparsedData,
    HidD_GetAttributes, HidD_GetPreparsedData, HidP_GetCaps,
};
use windows_sys::Win32::Foundation::{
    CloseHandle, GENERIC_READ, GENERIC_WRITE, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING, WriteFile,
};

use super::*;

fn write_bytes(handle: HANDLE, bytes: &[u8]) -> bool {
    let mut written = 0u32;
    // SAFETY: `handle` is open for write and `bytes` is valid for `bytes.len()`.
    let ok = unsafe {
        WriteFile(
            handle,
            bytes.as_ptr(),
            bytes.len() as u32,
            &mut written,
            null_mut(),
        )
    };
    ok != 0 && written == bytes.len() as u32
}

struct Device {
    handle: HANDLE,
    family: Family,
    out_len: usize,
    name: String,
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: owned exclusively by this struct.
        unsafe { CloseHandle(self.handle) };
    }
}

impl Device {
    fn write_report(&self, frame: &[u8]) -> bool {
        let len = self.out_len.max(frame.len()).max(8);
        write_bytes(self.handle, &padded(frame.to_vec(), len))
    }

    fn write_reg(&self, addr: u16, data: &[u8]) -> bool {
        let mut frame = Vec::with_capacity(6 + data.len());
        frame.extend_from_slice(&[
            0x0F,
            0x03,
            0x20,
            (addr >> 8) as u8,
            addr as u8,
            data.len() as u8,
        ]);
        frame.extend_from_slice(data);
        self.write_report(&frame)
    }

    fn init(&mut self, cfg: &Config, initial: Rgb) -> bool {
        match self.family {
            Family::JoyUni => {
                let ok = self.write_report(&[0x07, 0x06, 0x07, 0x01, 100, 0, 1]);
                thread::sleep(Duration::from_millis(5));
                ok
            }
            Family::Cyclone => {
                let ok = self.write_reg(0x0004, &[100]);
                thread::sleep(Duration::from_millis(60));
                ok
            }
            Family::G7Pro8k => {
                let mut ok = self.write_reg(0x0000, &[0x01]);
                thread::sleep(Duration::from_millis(40));
                if ok {
                    ok = self.write_reg(0x0001, &[100]);
                    thread::sleep(Duration::from_millis(40));
                }
                ok
            }
            Family::Nova2Lite => true,
            Family::Custom(index) => {
                let Some(custom) = cfg.custom.get(index) else {
                    return false;
                };
                let count = custom.init.len();
                for (i, tmpl) in custom.init.iter().enumerate() {
                    let bytes = resolve_template(tmpl, initial);
                    let target = custom
                        .length
                        .unwrap_or(self.out_len.max(bytes.len()))
                        .max(bytes.len());
                    if !write_bytes(self.handle, &padded(bytes, target)) {
                        return false;
                    }
                    if i + 1 < count && custom.gap_ms > 0 {
                        thread::sleep(Duration::from_millis(custom.gap_ms));
                    }
                }
                true
            }
        }
    }

    fn set_colour(&mut self, cfg: &Config, colour: Rgb) -> bool {
        match self.family {
            Family::JoyUni => {
                let (h, s, v) = hsv8(colour);
                for name in [0u8, 2, 3, 4, 5, 6] {
                    let frame = [
                        0x07, 0x10, 0x07, 0x03, name, h, s, v, h, s, v, h, s, v, h, s, v,
                    ];
                    if !self.write_report(&frame) {
                        return false;
                    }
                    thread::sleep(Duration::from_millis(3));
                }
                true
            }
            Family::Cyclone => {
                let [r, g, b] = colour;
                let mut payload = vec![0x01, 0x05, 0x0A, 0x32];
                for _ in 0..7 {
                    payload.extend_from_slice(&[r, g, b]);
                }
                payload.resize(0x3A, 0);
                if !self.write_reg(0x0001, &payload) {
                    return false;
                }
                thread::sleep(Duration::from_millis(60));
                for reg in [0x0005u16, 0x0008, 0x000E, 0x0011] {
                    if !self.write_reg(reg, &[r, g, b]) {
                        return false;
                    }
                    thread::sleep(Duration::from_millis(60));
                }
                true
            }
            Family::G7Pro8k => {
                let (hue, s, v) = hsv_deg(colour);
                let block = [(hue >> 8) as u8, (hue & 0xFF) as u8, s, v];
                for addr in [0x000Cu16, 0x0010, 0x0014, 0x0018] {
                    if !self.write_reg(addr, &block) {
                        return false;
                    }
                    thread::sleep(Duration::from_millis(40));
                }
                true
            }
            Family::Nova2Lite => {
                let [r, g, b] = colour;
                let mut payload = [0u8; 64];
                payload[0..9].copy_from_slice(&[0x05, 0x08, 0x0A, 0x01, 0x03, r, g, b, 0x00]);
                payload[9] = payload[0..9]
                    .iter()
                    .fold(0u8, |acc, &x| acc.wrapping_add(x));
                let mut buf = [0u8; 65];
                buf[1..65].copy_from_slice(&payload);
                write_bytes(self.handle, &buf)
            }
            Family::Custom(index) => {
                let Some(custom) = cfg.custom.get(index) else {
                    return false;
                };
                let count = custom.update.len();
                for (i, tmpl) in custom.update.iter().enumerate() {
                    let bytes = resolve_template(tmpl, colour);
                    let target = custom
                        .length
                        .unwrap_or(self.out_len.max(bytes.len()))
                        .max(bytes.len());
                    if !write_bytes(self.handle, &padded(bytes, target)) {
                        return false;
                    }
                    if i + 1 < count && custom.gap_ms > 0 {
                        thread::sleep(Duration::from_millis(custom.gap_ms));
                    }
                }
                true
            }
        }
    }
}

fn read_caps(handle: HANDLE, caps: &mut HIDP_CAPS) -> bool {
    // SAFETY: `handle` is an open HID handle; preparsed data is freed before returning.
    unsafe {
        let mut preparsed = 0isize;
        if !HidD_GetPreparsedData(handle, &mut preparsed) {
            return false;
        }
        let status = HidP_GetCaps(preparsed, caps);
        HidD_FreePreparsedData(preparsed);
        status == HIDP_STATUS_SUCCESS
    }
}

fn open_matching(cfg: &Config) -> Option<Device> {
    for mut path in super::super::playstation::hid_paths() {
        // By name first: opening a device to ask what it is holds up
        // some of them, and none but a few makers' are ours to open.
        if !wanted_maker(cfg, &String::from_utf16_lossy(&path)) {
            continue;
        }
        path.push(0);
        let open = |access: u32| {
            // SAFETY: a NUL-terminated path, no security attributes.
            unsafe {
                CreateFileW(
                    path.as_ptr(),
                    access,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    null(),
                    OPEN_EXISTING,
                    0,
                    null_mut(),
                )
            }
        };
        let probe = open(0);
        if probe == INVALID_HANDLE_VALUE {
            continue;
        }
        let mut attrs = HIDD_ATTRIBUTES {
            Size: size_of::<HIDD_ATTRIBUTES>() as u32,
            ..Default::default()
        };
        // SAFETY: plain data.
        let mut caps: HIDP_CAPS = unsafe { std::mem::zeroed() };
        // SAFETY: the handle just opened, closed right after.
        let ok = unsafe { HidD_GetAttributes(probe, &mut attrs) } && read_caps(probe, &mut caps);
        // SAFETY: as above.
        unsafe { CloseHandle(probe) };
        if !ok {
            continue;
        }
        if let Some((pin_vid, pin_pid)) = cfg.pin
            && (attrs.VendorID != pin_vid || attrs.ProductID != pin_pid)
        {
            continue;
        }
        let out_len = caps.OutputReportByteLength as usize;
        let Some((family, name)) =
            match_pad(cfg, attrs.VendorID, attrs.ProductID, caps.UsagePage, out_len)
        else {
            continue;
        };
        let mut handle = open(GENERIC_READ | GENERIC_WRITE);
        if handle == INVALID_HANDLE_VALUE {
            handle = open(GENERIC_WRITE);
        }
        if handle == INVALID_HANDLE_VALUE {
            continue;
        }
        return Some(Device {
            handle,
            family,
            out_len,
            name,
        });
    }
    None
}

pub(super) fn run() {
    let cfg = Config::load();
    let fixed_colour = std::env::var("PAD_LIGHTS_TEST_COLOR")
        .ok()
        .and_then(|t| parse_colour_hex(&t))
        .or_else(|| {
            std::env::var("GAMESIR_LIGHTS_TEST_COLOR")
                .ok()
                .and_then(|t| parse_colour_hex(&t))
        })
        .or(cfg.colour);

    let mut pad: Option<Device> = None;
    let mut last_colour: Option<Rgb> = None;
    let mut looks = Looks::new(Instant::now());
    let mut focus_resync = xbox_led::FocusResync::new();

    while !STOP.load(Relaxed) {
        if !xbox_led::other_active() {
            if pad.take().is_some() {
                last_colour = None;
            }
            thread::park_timeout(Duration::from_secs(2));
            continue;
        }
        if focus_resync.take_due(xbox_led::focus_resync_gen(), Instant::now()) {
            last_colour = None;
        }
        let wanted = fixed_colour.or_else(xbox_led::padlights_color);
        let Some(colour) = wanted else {
            if let Some(deadline) = focus_resync.next_deadline() {
                thread::park_timeout(deadline.saturating_duration_since(Instant::now()));
            } else {
                thread::park_timeout(Duration::from_secs(1));
            }
            continue;
        };
        if pad.is_none() {
            let (changes, told) = xbox_led::hid_changes();
            if looks.due(changes, told, Instant::now())
                && let Some(mut device) = open_matching(&cfg)
            {
                if device.init(&cfg, colour) {
                    tracing::info!(pad = %device.name, "PadLights: connected");
                    pad = Some(device);
                    last_colour = None;
                } else {
                    tracing::debug!(pad = %device.name, "PadLights: init write failed");
                }
            }
        }
        if let Some(device) = pad.as_mut()
            && last_colour != Some(colour)
        {
            if device.set_colour(&cfg, colour) {
                last_colour = Some(colour);
            } else {
                tracing::info!(pad = %device.name, "PadLights: write failed, rescanning");
                pad = None;
                last_colour = None;
                looks = Looks::new(Instant::now());
            }
        }
        // A new colour or device wakes this sooner.
        let most = Duration::from_millis(if pad.is_some() { 250 } else { 1000 });
        let wait = focus_resync
            .next_deadline()
            .map_or(most, |d| d.saturating_duration_since(Instant::now()));
        thread::park_timeout(wait.min(most));
    }
}
