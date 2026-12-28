//! The screen's refresh rate, for whole-refresh VSync (`crate::host`).
//! Adapted from larp-more-better v0.8.0 (GPL-3.0-or-later).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refresh {
    pub num: u32,
    pub den: u32,
}

impl Refresh {
    pub const fn hz(hz: u32) -> Self {
        Self { num: hz, den: 1 }
    }
}

pub(crate) mod outputrate {
    use super::Refresh;
    use std::sync::{Mutex, PoisonError};

    pub(crate) fn exact_refresh(hwnd: usize) -> Option<Refresh> {
        static READ: Mutex<Option<((usize, u64), Option<Refresh>)>> = Mutex::new(None);
        let output = (hwnd, crate::host::display_revision());
        let mut read = READ.lock().unwrap_or_else(PoisonError::into_inner);
        match *read {
            Some((seen, refresh)) if seen == output => refresh,
            _ => {
                let refresh = monitor_device(hwnd).and_then(|device| display_config_refresh(&device));
                *read = Some((output, refresh));
                refresh
            }
        }
    }

    fn monitor_device(hwnd: usize) -> Option<[u16; 32]> {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::Graphics::Gdi::{
            GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MONITORINFOEXW, MonitorFromWindow,
        };
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
        // SAFETY: plain GDI monitor query; `info.monitorInfo.cbSize` is set.
        let known = unsafe {
            GetMonitorInfoW(
                MonitorFromWindow(HWND(hwnd as *mut _), MONITOR_DEFAULTTONEAREST),
                std::ptr::from_mut(&mut info).cast::<MONITORINFO>(),
            )
        };
        known.as_bool().then_some(info.szDevice)
    }

    fn same_device(a: &[u16; 32], b: &[u16; 32]) -> bool {
        let end = |n: &[u16; 32]| n.iter().position(|&c| c == 0).unwrap_or(n.len());
        let (a, b) = (&a[..end(a)], &b[..end(b)]);
        a.len() == b.len()
            && a.iter().zip(b).all(|(x, y)| {
                char::from_u32(u32::from(*x)).map(|c| c.to_ascii_lowercase())
                    == char::from_u32(u32::from(*y)).map(|c| c.to_ascii_lowercase())
            })
    }

    const QDC_ONLY_ACTIVE_PATHS: u32 = 2;
    const DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME: i32 = 1;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DisplayConfigRational {
        numerator: u32,
        denominator: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DisplayConfigPathSourceInfo {
        adapter_id: [u32; 2],
        id: u32,
        mode_info_idx: u32,
        status_flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DisplayConfigPathTargetInfo {
        adapter_id: [u32; 2],
        id: u32,
        mode_info_idx: u32,
        output_technology: i32,
        rotation: i32,
        scaling: i32,
        refresh_rate: DisplayConfigRational,
        scan_line_ordering: i32,
        target_available: i32,
        status_flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DisplayConfigPathInfo {
        source_info: DisplayConfigPathSourceInfo,
        target_info: DisplayConfigPathTargetInfo,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DisplayConfigModeInfo {
        info_type: i32,
        id: u32,
        adapter_id: [u32; 2],
        payload: [u64; 6],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DisplayConfigDeviceInfoHeader {
        kind: i32,
        size: u32,
        adapter_id: [u32; 2],
        id: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DisplayConfigSourceDeviceName {
        header: DisplayConfigDeviceInfoHeader,
        view_gdi_device_name: [u16; 32],
    }

    impl Default for DisplayConfigSourceDeviceName {
        fn default() -> Self {
            Self {
                header: DisplayConfigDeviceInfoHeader::default(),
                view_gdi_device_name: [0; 32],
            }
        }
    }

    // Exact Win32 ABI sizes verified against windows-0.61.3 Win32::Devices::Display.
    const _: () = {
        assert!(size_of::<DisplayConfigPathInfo>() == 72);
        assert!(size_of::<DisplayConfigModeInfo>() == 64);
        assert!(size_of::<DisplayConfigDeviceInfoHeader>() == 20);
        assert!(size_of::<DisplayConfigSourceDeviceName>() == 84);
    };

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetDisplayConfigBufferSizes(
            flags: u32,
            num_path_array_elements: *mut u32,
            num_mode_info_array_elements: *mut u32,
        ) -> i32;
        fn QueryDisplayConfig(
            flags: u32,
            num_path_array_elements: *mut u32,
            path_array: *mut DisplayConfigPathInfo,
            num_mode_info_array_elements: *mut u32,
            mode_info_array: *mut DisplayConfigModeInfo,
            current_topology_id: *mut i32,
        ) -> i32;
        fn DisplayConfigGetDeviceInfo(request_packet: *mut DisplayConfigDeviceInfoHeader) -> i32;
    }

    fn display_config_refresh(device: &[u16; 32]) -> Option<Refresh> {
        let (mut paths_len, mut modes_len) = (0u32, 0u32);
        // SAFETY: standard two-call user32 QueryDisplayConfig sequence using
        // ABI-verified repr(C) structs matching Win32::Devices::Display.
        unsafe {
            if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut paths_len, &mut modes_len) != 0 {
                return None;
            }
            let mut paths = vec![DisplayConfigPathInfo::default(); paths_len as usize];
            let mut modes = vec![DisplayConfigModeInfo::default(); modes_len as usize];
            if QueryDisplayConfig(
                QDC_ONLY_ACTIVE_PATHS,
                &mut paths_len,
                paths.as_mut_ptr(),
                &mut modes_len,
                modes.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != 0
            {
                return None;
            }
            paths.truncate(paths_len as usize);
            paths.iter().find_map(|path| {
                let mut name = DisplayConfigSourceDeviceName {
                    header: DisplayConfigDeviceInfoHeader {
                        kind: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
                        size: size_of::<DisplayConfigSourceDeviceName>() as u32,
                        adapter_id: path.source_info.adapter_id,
                        id: path.source_info.id,
                    },
                    ..Default::default()
                };
                if DisplayConfigGetDeviceInfo((&raw mut name).cast()) != 0
                    || !same_device(&name.view_gdi_device_name, device)
                {
                    return None;
                }
                let rate = path.target_info.refresh_rate;
                rational(rate.numerator, rate.denominator)
            })
        }
    }

    fn rational(num: u32, den: u32) -> Option<Refresh> {
        (num != 0 && den != 0 && num / den > 1).then_some(Refresh { num, den })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const NTSC: Refresh = Refresh { num: 144_000, den: 1001 };

        #[test]
        fn device_names_match_without_case_and_rates_need_a_real_ratio() {
            let mut a = [0u16; 32];
            let mut b = [0u16; 32];
            for (i, c) in r"\\.\DISPLAY1".encode_utf16().enumerate() {
                a[i] = c;
            }
            for (i, c) in r"\\.\display1".encode_utf16().enumerate() {
                b[i] = c;
            }
            assert!(same_device(&a, &b));
            b[11] = u16::from(b'2');
            assert!(!same_device(&a, &b));
            assert_eq!(rational(144_000, 1001), Some(NTSC));
            assert_eq!(rational(0, 1), None);
            assert_eq!(rational(60, 0), None);
            assert_eq!(rational(1, 1), None);
        }
    }
}

#[cfg(test)]
pub(crate) mod counting {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
    }

    fn count() {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
    }

    struct Counting;

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            count();
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            count();
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            count();
            unsafe { System.realloc(ptr, layout, size) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static COUNTING: Counting = Counting;

    pub(crate) fn allocations<R>(f: impl FnOnce() -> R) -> (R, u64) {
        let before = ALLOCATIONS.with(Cell::get);
        let r = f();
        (r, ALLOCATIONS.with(Cell::get) - before)
    }
}
