use serde::Serialize;
use windows::{
    Win32::{
        Graphics::Dxgi::{
            CreateDXGIFactory1, DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE,
            DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter1, IDXGIFactory1, IDXGIFactory6,
        },
        System::LibraryLoader::{GetModuleHandleW, GetProcAddress},
    },
    core::{Interface, s, w},
};

use crate::cpu_profile::{self, AutoChoice, CpuInfo, Profile};

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Hardware {
    pub gpu: Option<String>,
    pub display_width: Option<u32>,
    pub display_height: Option<u32>,
    pub estimated_vram_mib: Option<i64>,
    pub vram_bytes: Option<usize>,
    /// DXGI local-memory budget the OS grants this process (`QueryVideoMemoryInfo`).
    pub vram_budget_bytes: Option<u64>,
    pub ram_bytes: Option<u64>,
    pub logical_cores: usize,
    pub os: String,
    pub cpu: CpuInfo,
    pub cpu_auto: AutoChoice,
    pub cpu_profiles: Vec<Profile>,
}

// Adapted from VODKA 94ca6b8 (GPL-3.0-or-later). Match larp-ultrawide's
// physical primary screen size even when Windows display scaling is active.
fn primary_display() -> Option<(u32, u32)> {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetSystemMetrics(index: i32) -> i32;
        fn SetThreadDpiAwarenessContext(context: isize) -> isize;
    }
    // SAFETY: use the documented per-monitor V2 context and restore it on this thread.
    unsafe {
        let previous = SetThreadDpiAwarenessContext(-4);
        let (w, h) = (GetSystemMetrics(0), GetSystemMetrics(1));
        if previous != 0 {
            SetThreadDpiAwarenessContext(previous);
        }
        (w > 0 && h > 0).then_some((w as u32, h as u32))
    }
}

pub(crate) fn output_size(opt: &crate::LaunchOptions, display: Option<(u32, u32)>) -> String {
    if opt.resolution != crate::settings::DEFAULT {
        return opt.resolution.clone();
    }
    if let Some((w @ 640..=7680, h @ 360..=4320)) = display.filter(|_| opt.ultrawide) {
        return format!("{w}x{h}");
    }
    // Tequila leaves Auto unset on both consoles, without a preset clamp.
    if opt.console == "series-x" {
        "3840x2160"
    } else {
        "1920x1080"
    }
    .into()
}

fn finish(
    gpu: Option<String>,
    vram_bytes: Option<usize>,
    vram_budget_bytes: Option<u64>,
    os: String,
) -> Hardware {
    let cpu = cpu_profile::detect();
    let ram = crate::config::host_ram();
    let display = primary_display();
    Hardware {
        display_width: display.map(|d| d.0),
        display_height: display.map(|d| d.1),
        estimated_vram_mib: None,
        gpu,
        vram_bytes,
        vram_budget_bytes,
        ram_bytes: (ram > 0).then_some(ram),
        logical_cores: cpu.logical_cores,
        os,
        cpu_auto: cpu_profile::auto_choice(&cpu),
        cpu_profiles: cpu_profile::profiles(&cpu),
        cpu,
    }
}

/// Cards of any other vendor cannot run the game.
pub(crate) const NVIDIA: u32 = 0x10de;

pub(crate) const REQUIREMENT: &str = "vikings-larp runs only on Windows with an NVIDIA graphics card.";

pub(crate) type Card = (IDXGIAdapter1, DXGI_ADAPTER_DESC1);

/// The graphics cards of this PC, the fastest first where Windows can tell. Empty when it does not
/// list them.
pub(crate) fn cards() -> Vec<Card> {
    // SAFETY: plain DXGI enumeration; the descriptors are filled by DXGI.
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
            return Vec::new();
        };
        let preferred = factory.cast::<IDXGIFactory6>().ok();
        (0..)
            .map_while(|index| {
                match &preferred {
                    Some(factory) => factory.EnumAdapterByGpuPreference(index, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE),
                    None => factory.EnumAdapters1(index),
                }
                .ok()
            })
            .filter_map(|adapter: IDXGIAdapter1| adapter.GetDesc1().ok().map(|desc| (adapter, desc)))
            .filter(|(_, desc)| is_card(desc))
            .collect()
    }
}

/// Not the software renderer of Windows, nor a virtual display (Parsec, remote desktop): those have
/// no memory of their own. The integrated graphics of a processor can have none either.
fn is_card(desc: &DXGI_ADAPTER_DESC1) -> bool {
    const INTEGRATED: [u32; 2] = [0x1002, 0x8086];
    desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0
        && (desc.VendorId, desc.DeviceId) != (0x1414, 0x8c)
        && (desc.DedicatedVideoMemory > 0 || desc.VendorId == NVIDIA || INTEGRATED.contains(&desc.VendorId))
}

/// The card the game runs on: the NVIDIA one, also where a laptop lists its integrated one first.
/// Without one, the first, to be named.
pub(crate) fn pick<T>(cards: &[(T, DXGI_ADAPTER_DESC1)]) -> Option<&(T, DXGI_ADAPTER_DESC1)> {
    cards.iter().find(|(_, desc)| desc.VendorId == NVIDIA).or(cards.first())
}

pub(crate) fn name(desc: &DXGI_ADAPTER_DESC1) -> String {
    String::from_utf16_lossy(&desc.Description).trim_end_matches('\0').to_owned()
}

/// Wine's ntdll has an export that the one of Windows has not.
pub(crate) fn on_wine() -> bool {
    // SAFETY: ntdll is part of every process, and only the address is looked at.
    unsafe {
        GetModuleHandleW(w!("ntdll.dll")).is_ok_and(|ntdll| GetProcAddress(ntdll, s!("wine_get_version")).is_some())
    }
}

/// Whether the game can run here, by the vendors of the cards. A PC whose cards could not be read
/// is let through: the game looks for itself.
fn supported(wine: bool, vendors: &[u32]) -> bool {
    !wine && (vendors.is_empty() || vendors.contains(&NVIDIA))
}

/// Refuses a start on a PC the game does not run on.
pub(crate) fn ensure_supported() -> anyhow::Result<()> {
    let vendors: Vec<u32> = cards().iter().map(|(_, desc)| desc.VendorId).collect();
    anyhow::ensure!(supported(on_wine(), &vendors), REQUIREMENT);
    Ok(())
}

pub fn detect() -> Hardware {
    use windows::{
        Wdk::System::SystemServices::RtlGetVersion,
        Win32::{
            Graphics::Dxgi::{DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3},
            System::SystemInformation::OSVERSIONINFOW,
        },
    };

    let mut version = OSVERSIONINFOW {
        dwOSVersionInfoSize: std::mem::size_of::<OSVERSIONINFOW>() as u32,
        ..Default::default()
    };
    let cards = cards();
    let adapter = pick(&cards);
    let budget = adapter.and_then(|(adapter, _)| {
        let adapter = adapter.cast::<IDXGIAdapter3>().ok()?;
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: node 0 exists on every adapter; `info` is a writable out value.
        unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }
            .ok()?;
        (info.Budget > 0).then_some(info.Budget)
    });
    let adapter = adapter.map(|(_, desc)| desc);
    // SAFETY: ntdll fills the sized version structure.
    let os = if unsafe { RtlGetVersion(&mut version) }.is_ok() {
        let name = if version.dwBuildNumber >= 22000 {
            "Windows 11"
        } else {
            "Windows"
        };
        format!(
            "{name} · {}.{}.{}",
            version.dwMajorVersion, version.dwMinorVersion, version.dwBuildNumber
        )
    } else {
        "Windows".into()
    };
    finish(
        adapter.map(name),
        adapter.map(|desc| desc.DedicatedVideoMemory),
        budget,
        os,
    )
}

#[test]
fn auto_ultrawide_budgets_native_pixels_and_preserves_explicit_modes() {
    use crate::{Config, budget, settings::Values};
    let mut hw = finish(None, Some(10 << 30), None, String::new());
    let mut cfg = Config::default();
    let values = Values::new();
    for (console, fallback) in [("series-s", "1920x1080"), ("series-x", "3840x2160")] {
        cfg.launch.console = console.into();
        for (w, h) in [(3840, 1600), (5120, 2160), (5120, 1440), (2560, 1080)] {
            hw.display_width = Some(w);
            hw.display_height = Some(h);
            let display = Some((w, h));
            cfg.launch.ultrawide = true;
            cfg.launch.resolution = crate::settings::DEFAULT.into();
            let auto = budget::estimate(&hw, &cfg, &values);
            let native = format!("{w}x{h}");
            assert_eq!(output_size(&cfg.launch, display), native);
            assert_eq!(output_size(&cfg.launch, None), fallback);
            assert_eq!(output_size(&cfg.launch, Some((7681, 2160))), fallback);
            cfg.launch.ultrawide = false;
            assert_eq!(output_size(&cfg.launch, display), fallback);
            cfg.launch.resolution = native;
            assert_eq!(auto, budget::estimate(&hw, &cfg, &values));
            cfg.launch.ultrawide = true;
            cfg.launch.resolution = "3440x1440".into();
            assert_eq!(output_size(&cfg.launch, display), "3440x1440");
            assert_ne!(auto, budget::estimate(&hw, &cfg, &values));
        }
    }
}

#[cfg(test)]
fn card(vendor: u32, memory: usize) -> ((), DXGI_ADAPTER_DESC1) {
    ((), DXGI_ADAPTER_DESC1 { VendorId: vendor, DedicatedVideoMemory: memory, ..Default::default() })
}

#[test]
fn the_nvidia_card_is_picked_wherever_it_is_listed() {
    let picked = |cards: &[((), DXGI_ADAPTER_DESC1)]| pick(cards).map(|(_, desc)| desc.VendorId);
    let (amd, intel, nvidia) = (card(0x1002, 512 << 20), card(0x8086, 0), card(NVIDIA, 8 << 30));
    assert_eq!(picked(&[amd, nvidia]), Some(NVIDIA));
    assert_eq!(picked(&[intel, amd, nvidia]), Some(NVIDIA));
    assert_eq!(picked(&[nvidia, intel]), Some(NVIDIA));
    // Without one, what there is still has a name.
    assert_eq!(picked(&[intel, amd]), Some(0x8086));
    assert_eq!(picked(&[]), None);
}

#[test]
fn only_graphics_cards_are_listed() {
    let software = DXGI_ADAPTER_DESC1 { Flags: DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, ..card(NVIDIA, 1 << 30).1 };
    for (desc, listed) in [
        (card(NVIDIA, 8 << 30).1, true),
        (card(0x8086, 0).1, true),
        (card(0x1002, 0).1, true),
        (card(0x15ad, 1 << 30).1, true),
        (card(0x1414, 0).1, false),
        (software, false),
    ] {
        assert_eq!(is_card(&desc), listed, "{:#x}", desc.VendorId);
    }
}

#[test]
fn a_start_is_refused_only_where_the_game_cannot_run() {
    assert!(supported(false, &[NVIDIA]));
    assert!(supported(false, &[0x8086, NVIDIA]));
    assert!(!supported(false, &[0x1002]));
    assert!(!supported(false, &[0x8086, 0x1002]));
    // The cards could not be read: the game looks for itself.
    assert!(supported(false, &[]));
    assert!(!supported(true, &[NVIDIA]));
    assert!(!supported(true, &[]));
    assert!(!on_wine());
    crate::assert_translated(REQUIREMENT);
}
