// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
//! Built-in Ada MFG provider support. A provider can expose up to five
//! generated frames. The presenter's separate count limit still applies.
//!
//! On the first DLSS-G presents, check the adapter by LUID and skip external
//! proxies. Auto mode enables the built-in path on Ada. The existing loader
//! also uses LARP_MFG_UNLOCKER for external DLL paths.
//!
//! Require a unique gate, forward displacement in 0x10..=0x400, the expected
//! comparison, SEH entries and an executable read-only page. Only the loaded
//! provider image changes. Missing or rejected gates request 2x next frame.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

/// NVIDIA GPU architecture class used for MFG unlocker policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Blackwell,
    Ada,
    AmpereTuring,
    Other,
}

impl Arch {
    const fn to_u8(self) -> u8 {
        match self {
            Arch::Blackwell => 0,
            Arch::Ada => 1,
            Arch::AmpereTuring => 2,
            Arch::Other => 3,
        }
    }

    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Arch::Blackwell),
            1 => Some(Arch::Ada),
            2 => Some(Arch::AmpereTuring),
            3 => Some(Arch::Other),
            _ => None,
        }
    }
}

const ARCH_UNSET: u8 = u8::MAX;
const IMAGE_DOS_SIGNATURE: u16 = 0x5A4D;
const IMAGE_NT_SIGNATURE: u32 = 0x0000_4550;
const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const IMAGE_NT_OPTIONAL_HDR64_MAGIC: u16 = 0x020B;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;

/// 13-byte `ngx_mfg_gate` signature in `nvngx_dlssg.dll` (310.1+):
/// `test dl, dl; jz +disp32; mov esi, <3|5>`.
const GATE_SIG_HEAD: [u8; 2] = [0x84, 0xd2];
const GATE_ORIG_JCC: [u8; 2] = [0x0f, 0x84];
const GATE_PATCHED_JMP: [u8; 2] = [0xeb, 0x04];
const GATE_TARGET_CMP_R8D_1: [u8; 4] = [0x41, 0x83, 0xf8, 0x01];
const GATE_DISP32_MIN: i32 = 0x10;
const GATE_DISP32_MAX: i32 = 0x400;

const MFG_FAMILY_MAJOR: u16 = 310;

static ARCH: AtomicU8 = AtomicU8::new(ARCH_UNSET);
static EXTERNAL_LOADED: AtomicBool = AtomicBool::new(false);
static WINMM_PROXY_LOADED: AtomicBool = AtomicBool::new(false);
static GATE_PATCHED: AtomicBool = AtomicBool::new(false);
static GATE_MISSING: AtomicBool = AtomicBool::new(false);
static GATE_REJECTED: AtomicBool = AtomicBool::new(false);
static GATE_MAX_GENERATED: AtomicU32 = AtomicU32::new(5);

/// `LARP_MFG_UNLOCKER` as asked: unset, empty, `auto` or an unknown value is `Auto`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Auto,
    On,
    Off,
}

pub(crate) fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "true" | "on") => Mode::On,
        Some("0" | "false" | "off") => Mode::Off,
        _ => Mode::Auto,
    }
}

/// The `LARP_MFG_UNLOCKER` mode of this process.
pub fn mode() -> Mode {
    parse_mode(std::env::var("LARP_MFG_UNLOCKER").ok().as_deref())
}

pub(crate) fn enabled_for(mode: Mode, arch: Arch, winmm_proxy: bool) -> bool {
    match mode {
        Mode::On => true,
        Mode::Off => false,
        Mode::Auto => arch == Arch::Ada && !winmm_proxy,
    }
}

pub fn enabled() -> bool {
    let mode = mode();
    match mode {
        Mode::Auto => enabled_for(mode, arch(), winmm_proxy_loaded()),
        _ => enabled_for(mode, Arch::Other, false),
    }
}

/// Records a non-system `winmm.dll` beside `larp.exe` that was not loaded as the MFG Unlocker.
pub fn set_winmm_proxy_loaded(loaded: bool) {
    WINMM_PROXY_LOADED.store(loaded, Ordering::Release);
}

/// Whether a non-system `winmm.dll` proxy beside `larp.exe` is loaded.
pub fn winmm_proxy_loaded() -> bool {
    WINMM_PROXY_LOADED.load(Ordering::Acquire)
}

/// Records whether an external `mfg\winmm.dll` / `MFGUnlocker.dll` was loaded.
pub fn set_external_loaded(loaded: bool) {
    EXTERNAL_LOADED.store(loaded, Ordering::Release);
}

/// Whether an external `mfg\winmm.dll` / `MFGUnlocker.dll` is loaded.
pub fn external_loaded() -> bool {
    EXTERNAL_LOADED.load(Ordering::Acquire)
}

/// Whether the Ada `ngx_mfg_gate` in a loaded `nvngx_dlssg*.dll` has been patched.
pub fn gate_patched() -> bool {
    GATE_PATCHED.load(Ordering::Acquire)
}

pub(crate) fn classify_adapter_description(description: &str) -> Arch {
    let upper = description.to_ascii_uppercase();
    let has_ada = upper
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| w == "ADA");
    if has_ada || upper.contains("L40") || (upper.contains("RTX 40") && !upper.contains("QUADRO")) {
        Arch::Ada
    } else if (upper.contains("RTX 50") && !upper.contains("QUADRO")) || upper.contains("BLACKWELL")
    {
        Arch::Blackwell
    } else if upper.contains("RTX 30")
        || upper.contains("RTX 20")
        || upper.contains("RTX A")
        || upper.contains("QUADRO RTX")
        || upper.contains("TITAN RTX")
    {
        Arch::AmpereTuring
    } else {
        Arch::Other
    }
}

fn arch_from_desc(
    desc: &windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_DESC1,
    skip_flags: u32,
) -> Option<Arch> {
    if (desc.Flags & skip_flags) != 0 || desc.VendorId != 0x10DE {
        return None;
    }
    let len = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    let name = String::from_utf16_lossy(&desc.Description[..len]);
    Some(classify_adapter_description(&name))
}

fn detect_arch_dxgi() -> Arch {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, CreateDXGIFactory2, DXGI_ADAPTER_FLAG_REMOTE,
        DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
        DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter1, IDXGIFactory1, IDXGIFactory6,
    };

    let skip_flags = (DXGI_ADAPTER_FLAG_SOFTWARE.0 | DXGI_ADAPTER_FLAG_REMOTE.0) as u32;
    let mut fallback: Option<Arch> = None;

    // SAFETY: standard DXGI factory creation and high-performance GPU enumeration.
    if let Ok(factory6) =
        unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) }
    {
        for index in 0..32 {
            // SAFETY: enumerating adapter indices sequentially on a live factory.
            let Ok(adapter) = (unsafe {
                factory6.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                    index,
                    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                )
            }) else {
                break;
            };
            // SAFETY: querying the adapter descriptor on a live adapter.
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                continue;
            };
            if let Some(detected) = arch_from_desc(&desc, skip_flags) {
                if detected != Arch::Other {
                    return detected;
                }
                fallback.get_or_insert(detected);
            }
        }
        if let Some(arch) = fallback {
            return arch;
        }
    }

    // SAFETY: standard DXGI factory creation and adapter enumeration.
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return Arch::Other;
    };
    for index in 0..32 {
        // SAFETY: enumerating adapter indices sequentially on a live factory.
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
            break;
        };
        // SAFETY: querying the adapter descriptor on a live adapter.
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        if let Some(detected) = arch_from_desc(&desc, skip_flags) {
            if detected != Arch::Other {
                return detected;
            }
            fallback.get_or_insert(detected);
        }
    }
    fallback.unwrap_or(Arch::Other)
}

/// Records the host D3D12 device adapter's architecture, overriding earlier DXGI enumeration.
pub fn set_device_adapter(luid: windows::Win32::Foundation::LUID) {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1,
        IDXGIFactory1, IDXGIFactory4,
    };

    // SAFETY: looking up the DXGI adapter matching `luid`.
    let adapter = unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter1>(luid))
            .ok()
    }
    .or_else(|| {
        // SAFETY: fallback enumeration over DXGI adapters comparing LUID.
        let factory = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }.ok()?;
        for index in 0..32 {
            let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
                break;
            };
            if let Ok(desc) = unsafe { adapter.GetDesc1() }
                && desc.AdapterLuid.LowPart == luid.LowPart
                && desc.AdapterLuid.HighPart == luid.HighPart
            {
                return Some(adapter);
            }
        }
        None
    });

    // A failed LUID lookup must not fall back to a different GPU in
    // the machine for a live provider patch.
    let Some(adapter) = adapter else {
        ARCH.store(Arch::Other.to_u8(), Ordering::Release);
        return;
    };
    // SAFETY: querying the adapter descriptor on a live adapter.
    let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
        ARCH.store(Arch::Other.to_u8(), Ordering::Release);
        return;
    };
    let len = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    let name = String::from_utf16_lossy(&desc.Description[..len]);
    ARCH.store(classify_adapter_description(&name).to_u8(), Ordering::Release);
}

/// Detected NVIDIA GPU architecture, cached in an overridable atomic via DXGI enumeration.
pub fn arch() -> Arch {
    if let Some(cached) = Arch::from_u8(ARCH.load(Ordering::Acquire)) {
        return cached;
    }
    let detected = detect_arch_dxgi();
    let _ = ARCH.compare_exchange(
        ARCH_UNSET,
        detected.to_u8(),
        Ordering::AcqRel,
        Ordering::Acquire,
    );
    Arch::from_u8(ARCH.load(Ordering::Acquire)).unwrap_or(detected)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExecSection {
    rva: u32,
    size: u32,
}

#[derive(Debug, PartialEq, Eq)]
struct PeLayout {
    size_of_image: u32,
    exec_sections: Vec<ExecSection>,
    resources: Option<ExecSection>,
}

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let slice = bytes.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_i32_le(bytes: &[u8], off: usize) -> Option<i32> {
    let slice = bytes.get(off..off.checked_add(4)?)?;
    Some(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn parse_pe_layout(headers: &[u8]) -> Option<PeLayout> {
    if read_u16_le(headers, 0)? != IMAGE_DOS_SIGNATURE {
        return None;
    }
    let e_lfanew = read_i32_le(headers, 0x3C)?;
    if !(0x40..=0x10_000).contains(&e_lfanew) {
        return None;
    }
    let nt = e_lfanew as usize;
    if read_u32_le(headers, nt)? != IMAGE_NT_SIGNATURE {
        return None;
    }
    let file_header = nt.checked_add(4)?;
    if read_u16_le(headers, file_header)? != IMAGE_FILE_MACHINE_AMD64 {
        return None;
    }
    let num_sections = usize::from(read_u16_le(headers, file_header + 2)?);
    let opt_size = usize::from(read_u16_le(headers, file_header + 16)?);
    if opt_size < 112 {
        return None;
    }
    let opt_header = file_header.checked_add(20)?;
    if read_u16_le(headers, opt_header)? != IMAGE_NT_OPTIONAL_HDR64_MAGIC {
        return None;
    }
    let size_of_image = read_u32_le(headers, opt_header + 56)?;
    let sec_table = opt_header.checked_add(opt_size)?;
    let table_bytes = num_sections.checked_mul(40)?;
    let _ = headers.get(sec_table..sec_table.checked_add(table_bytes)?)?;

    let mut exec_sections = Vec::new();
    for idx in 0..num_sections {
        let sec = sec_table + idx * 40;
        let virtual_size = read_u32_le(headers, sec + 8)?;
        let virtual_address = read_u32_le(headers, sec + 12)?;
        let raw_size = read_u32_le(headers, sec + 16)?;
        let characteristics = read_u32_le(headers, sec + 36)?;
        if (characteristics & IMAGE_SCN_MEM_EXECUTE) == 0 {
            continue;
        }
        let span = if virtual_size != 0 {
            virtual_size
        } else {
            raw_size
        };
        if virtual_address < size_of_image && span > 0 {
            exec_sections.push(ExecSection {
                rva: virtual_address,
                size: span.min(size_of_image - virtual_address),
            });
        }
    }
    Some(PeLayout {
        size_of_image,
        exec_sections,
        resources: resource_directory(headers, opt_header, opt_size, size_of_image),
    })
}

fn resource_directory(
    headers: &[u8],
    opt_header: usize,
    opt_size: usize,
    size_of_image: u32,
) -> Option<ExecSection> {
    const DIRECTORY_COUNT: usize = 108;
    const RESOURCE_ENTRY: usize = 112 + 2 * 8;
    if opt_size < RESOURCE_ENTRY + 8 || read_u32_le(headers, opt_header + DIRECTORY_COUNT)? < 3 {
        return None;
    }
    let rva = read_u32_le(headers, opt_header + RESOURCE_ENTRY)?;
    let size = read_u32_le(headers, opt_header + RESOURCE_ENTRY + 4)?;
    (rva != 0 && size != 0 && rva < size_of_image).then(|| ExecSection {
        rva,
        size: size.min(size_of_image - rva),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateKind {
    Unpatched,
    AlreadyPatched,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GateCandidate {
    rva: u32,
    patch_rva: u32,
    disp32: i32,
    target_rva: u32,
    kind: GateKind,
    max_gen: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateScanResult {
    Found(GateCandidate),
    NotFound,
    Ambiguous(usize),
    Invalid(&'static str),
}

struct ExecSlice<'a> {
    rva: u32,
    bytes: &'a [u8],
}

fn match_gate_window(win: &[u8]) -> Option<(GateKind, i32, u32)> {
    if win.len() < 13 || win[0..2] != GATE_SIG_HEAD {
        return None;
    }
    let kind = if win[2..4] == GATE_ORIG_JCC {
        GateKind::Unpatched
    } else if win[2..4] == GATE_PATCHED_JMP {
        GateKind::AlreadyPatched
    } else {
        return None;
    };
    let disp32 = i32::from_le_bytes([win[4], win[5], win[6], win[7]]);
    if !(GATE_DISP32_MIN..=GATE_DISP32_MAX).contains(&disp32) {
        return None;
    }
    if win[8] != 0xbe || !matches!(win[9], 3 | 5) || win[10..13] != [0x00, 0x00, 0x00] {
        return None;
    }
    Some((kind, disp32, u32::from(win[9])))
}

fn scan_and_validate_gate(
    sections: &[ExecSlice<'_>],
    size_of_image: u32,
    read_target_4: impl Fn(u32) -> Option<[u8; 4]>,
    verify_seh: impl Fn(u32, u32) -> bool,
) -> GateScanResult {
    let mut matches: Vec<(u32, GateKind, i32, u32)> = Vec::new();
    for sec in sections {
        for (offset, win) in sec.bytes.windows(13).enumerate() {
            if let Some((kind, disp32, max_gen)) = match_gate_window(win) {
                let Some(rva) = u32::try_from(offset)
                    .ok()
                    .and_then(|o| sec.rva.checked_add(o))
                else {
                    continue;
                };
                matches.push((rva, kind, disp32, max_gen));
            }
        }
    }
    if matches.is_empty() {
        return GateScanResult::NotFound;
    }
    if matches.len() != 1 {
        return GateScanResult::Ambiguous(matches.len());
    }

    let (rva, kind, disp32, max_gen) = matches[0];
    let Some(patch_rva) = rva.checked_add(2) else {
        return GateScanResult::Invalid("patch RVA overflow");
    };
    let target = i64::from(rva) + 8 + i64::from(disp32);
    if target < 0 || target + 4 > i64::from(size_of_image) {
        return GateScanResult::Invalid("gate branch target is outside module bounds");
    }
    let target_rva = target as u32;
    if read_target_4(target_rva) != Some(GATE_TARGET_CMP_R8D_1) {
        return GateScanResult::Invalid("gate branch target does not start with cmp r8d, 1");
    }
    let Some(seh_end_rva) = target_rva.checked_add(3) else {
        return GateScanResult::Invalid("SEH target RVA overflow");
    };
    if !verify_seh(rva, seh_end_rva) {
        return GateScanResult::Invalid(
            "gate site and branch target do not share valid SEH entries in this image",
        );
    }
    GateScanResult::Found(GateCandidate {
        rva,
        patch_rva,
        disp32,
        target_rva,
        kind,
        max_gen,
    })
}

fn is_readable_protect(protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD,
        PAGE_NOCACHE, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOMBINE, PAGE_WRITECOPY,
    };

    if (protect & (PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE)) != 0 {
        return false;
    }
    matches!(
        protect & 0xFF,
        PAGE_READONLY
            | PAGE_READWRITE
            | PAGE_WRITECOPY
            | PAGE_EXECUTE_READ
            | PAGE_EXECUTE_READWRITE
            | PAGE_EXECUTE_WRITECOPY
    )
}

fn range_is_readable(start: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};

    if len == 0 {
        return true;
    }
    let mut cursor = start as usize;
    let Some(end) = cursor.checked_add(len) else {
        return false;
    };
    while cursor < end {
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: `mbi` is valid stack storage for `VirtualQuery`.
        let queried = unsafe { VirtualQuery(cursor as *const _, &mut mbi, size_of_val(&mbi)) };
        if queried == 0 || mbi.State != MEM_COMMIT || !is_readable_protect(mbi.Protect) {
            return false;
        }
        let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        if region_end <= cursor {
            return false;
        }
        cursor = region_end;
    }
    true
}

#[derive(Debug, PartialEq, Eq)]
enum PatchOutcome {
    Patched { rva: u32, max_gen: u32 },
    AlreadyPatched { max_gen: u32 },
    GateMissing,
    Rejected(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProviderVerdict {
    Unlocked { max_gen: u32 },
    PreMultiFrame,
    GateMissing,
    Rejected,
}

impl ProviderVerdict {
    fn of(outcome: &PatchOutcome, version: Option<[u16; 4]>) -> Self {
        match (outcome, version) {
            (
                PatchOutcome::Patched { max_gen, .. } | PatchOutcome::AlreadyPatched { max_gen },
                _,
            ) => ProviderVerdict::Unlocked { max_gen: *max_gen },
            (PatchOutcome::GateMissing, Some([major, ..])) if major < MFG_FAMILY_MAJOR => {
                ProviderVerdict::PreMultiFrame
            }
            (PatchOutcome::GateMissing, _) => ProviderVerdict::GateMissing,
            (PatchOutcome::Rejected(_), _) => ProviderVerdict::Rejected,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GateSummary {
    patched: bool,
    missing: bool,
    rejected: bool,
    max_gen: u32,
}

fn summarize_providers(providers: &[(Option<[u16; 4]>, ProviderVerdict)]) -> Option<GateSummary> {
    let newest = providers.iter().filter_map(|(version, _)| *version).max();
    let verdicts: Vec<ProviderVerdict> = providers
        .iter()
        .filter(|(version, _)| version.is_none() || *version == newest)
        .map(|(_, verdict)| *verdict)
        .collect();
    if verdicts.is_empty() {
        return None;
    }
    let unlocked_max = verdicts
        .iter()
        .filter_map(|v| match v {
            ProviderVerdict::Unlocked { max_gen } => Some(*max_gen),
            _ => None,
        })
        .min();
    let rejected = verdicts.contains(&ProviderVerdict::Rejected);
    let modern_missing = verdicts.contains(&ProviderVerdict::GateMissing);
    let missing = modern_missing
        || (unlocked_max.is_none() && verdicts.contains(&ProviderVerdict::PreMultiFrame));
    let patched = unlocked_max.is_some() && !rejected && !modern_missing;
    Some(GateSummary {
        patched,
        missing,
        rejected,
        max_gen: unlocked_max.unwrap_or(1).clamp(1, 5),
    })
}

pub(crate) fn file_version(file: &[u8]) -> Option<[u16; 4]> {
    // The signature, then the structure's version where the whole is sought.
    let start = [0xFEEF_04BD_u32.to_le_bytes(), 0x0001_0000_u32.to_le_bytes()].concat();
    let at = file.windows(start.len()).position(|w| w == start)?;
    let u32_at = |at: usize| Some(u32::from_le_bytes(file.get(at..at + 4)?.try_into().ok()?));
    let (most, least) = (u32_at(at + 8)?, u32_at(at + 12)?);
    Some([
        (most >> 16) as u16,
        most as u16,
        (least >> 16) as u16,
        least as u16,
    ])
}

fn module_version(base: *const u8, layout: &PeLayout) -> Option<[u16; 4]> {
    let resources = layout.resources?;
    let ptr = unsafe { base.add(resources.rva as usize) };
    if !range_is_readable(ptr, resources.size as usize) {
        return None;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, resources.size as usize) };
    file_version(bytes)
}

fn loaded_layout(base: *const u8) -> Result<PeLayout, &'static str> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};

    if base.is_null() {
        return Err("null module handle");
    }

    let mut hdr_mbi = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: `hdr_mbi` is valid stack storage for `VirtualQuery`.
    if unsafe { VirtualQuery(base.cast(), &mut hdr_mbi, size_of_val(&hdr_mbi)) } == 0
        || hdr_mbi.State != MEM_COMMIT
        || !is_readable_protect(hdr_mbi.Protect)
    {
        return Err("module header is not readable");
    }
    let hdr_avail = (hdr_mbi.BaseAddress as usize)
        .saturating_add(hdr_mbi.RegionSize)
        .saturating_sub(base as usize)
        .min(0x10_000);
    if hdr_avail < 0x100 {
        return Err("module header region too small");
    }
    // SAFETY: `VirtualQuery` confirmed `hdr_avail` committed readable bytes starting at `base`.
    let header_bytes = unsafe { std::slice::from_raw_parts(base, hdr_avail) };
    parse_pe_layout(header_bytes).ok_or("invalid PE64 header")
}

fn loaded_module_version(module: windows_sys::Win32::Foundation::HMODULE) -> Option<[u16; 4]> {
    let base = module as *const u8;
    loaded_layout(base)
        .ok()
        .and_then(|layout| module_version(base, &layout))
}

fn inspect_and_patch_module(module: windows_sys::Win32::Foundation::HMODULE) -> PatchOutcome {
    use std::sync::atomic::AtomicU16;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        FlushInstructionCache, RtlLookupFunctionEntry,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, VirtualProtect, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let base = module as *const u8;
    let layout = match loaded_layout(base) {
        Ok(layout) => layout,
        Err(why) => return PatchOutcome::Rejected(why),
    };

    let mut sections = Vec::with_capacity(layout.exec_sections.len());
    for sec in &layout.exec_sections {
        // SAFETY: `sec.rva` is bounded by `size_of_image`, and `range_is_readable` checks pages before slicing.
        let sec_ptr = unsafe { base.add(sec.rva as usize) };
        if !range_is_readable(sec_ptr, sec.size as usize) {
            return PatchOutcome::Rejected(
                "cannot verify unique gate across all executable sections",
            );
        }
        // SAFETY: `range_is_readable` confirmed every page in `[sec_ptr .. sec_ptr + sec.size]` is committed & readable.
        let bytes = unsafe { std::slice::from_raw_parts(sec_ptr, sec.size as usize) };
        sections.push(ExecSlice {
            rva: sec.rva,
            bytes,
        });
    }

    let scan = scan_and_validate_gate(
        &sections,
        layout.size_of_image,
        |target_rva| {
            let end = target_rva.checked_add(4)?;
            if end > layout.size_of_image {
                return None;
            }
            // SAFETY: `target_rva + 4 <= size_of_image`, guarded by `range_is_readable`.
            let ptr = unsafe { base.add(target_rva as usize) };
            if !range_is_readable(ptr, 4) {
                return None;
            }
            // SAFETY: 4 readable bytes verified by `range_is_readable`.
            Some(unsafe { ptr.cast::<[u8; 4]>().read_unaligned() })
        },
        |rva, seh_end_rva| {
            let base_u64 = base as u64;
            let mut img_a = 0u64;
            let mut img_b = 0u64;
            // SAFETY: querying SEH unwind metadata for addresses within the loaded module.
            let fn_a = unsafe {
                RtlLookupFunctionEntry(base_u64 + u64::from(rva), &mut img_a, std::ptr::null_mut())
            };
            // SAFETY: querying SEH unwind metadata for addresses within the loaded module.
            let fn_b = unsafe {
                RtlLookupFunctionEntry(
                    base_u64 + u64::from(seh_end_rva),
                    &mut img_b,
                    std::ptr::null_mut(),
                )
            };
            !fn_a.is_null() && !fn_b.is_null() && img_a == base_u64 && img_b == base_u64
        },
    );

    let cand = match scan {
        GateScanResult::Found(cand) => cand,
        GateScanResult::NotFound => return PatchOutcome::GateMissing,
        GateScanResult::Ambiguous(_) => {
            return PatchOutcome::Rejected("multiple gate signature matches");
        }
        GateScanResult::Invalid(why) => return PatchOutcome::Rejected(why),
    };

    // SAFETY: `cand.patch_rva` lies inside a validated executable section of `module`.
    let patch_ptr = unsafe { base.add(cand.patch_rva as usize) };

    let mut mbi = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: `mbi` is valid stack storage for `VirtualQuery`.
    if unsafe { VirtualQuery(patch_ptr.cast(), &mut mbi, size_of_val(&mbi)) } == 0
        || mbi.State != MEM_COMMIT
    {
        return PatchOutcome::Rejected("patch page is not committed");
    }
    let remaining = (mbi.BaseAddress as usize)
        .saturating_add(mbi.RegionSize)
        .saturating_sub(patch_ptr as usize);
    if remaining < 2 {
        return PatchOutcome::Rejected("patch crosses memory region");
    }

    if cand.kind == GateKind::AlreadyPatched {
        let base_prot = mbi.Protect & 0xFF;
        if (mbi.Protect & PAGE_GUARD) == 0
            && matches!(
                base_prot,
                PAGE_EXECUTE_READ | PAGE_EXECUTE_WRITECOPY | PAGE_EXECUTE_READWRITE
            )
        {
            return PatchOutcome::AlreadyPatched {
                max_gen: cand.max_gen,
            };
        }
        return PatchOutcome::Rejected("unexpected page protection on already-patched gate");
    }

    if (mbi.Protect & 0xFF) != PAGE_EXECUTE_READ || (mbi.Protect & PAGE_GUARD) != 0 {
        return PatchOutcome::Rejected("gate page is not PAGE_EXECUTE_READ");
    }

    // Reject a split store on x86-64, including a page boundary.
    if (patch_ptr as usize) % 64 == 63 || mbi.AllocationBase != module.cast() {
        return PatchOutcome::Rejected("gate straddles a cache line or belongs to another mapping");
    }
    let mut old_protect = 0u32;
    // SAFETY: `patch_ptr` is within a committed `PAGE_EXECUTE_READ` region of at least 2 bytes.
    if unsafe {
        VirtualProtect(
            patch_ptr.cast(),
            2,
            PAGE_EXECUTE_WRITECOPY,
            &mut old_protect,
        )
    } == 0
    {
        return PatchOutcome::Rejected("VirtualProtect(PAGE_EXECUTE_WRITECOPY) failed");
    }

    // SAFETY: the image reference and writable page span the check,
    // store and cache flush. Restore the page even if another writer won.
    let result = unsafe {
        if old_protect != mbi.Protect
            || patch_ptr.cast::<[u8; 2]>().read_unaligned() != GATE_ORIG_JCC
        {
            Err("gate changed during inspection")
        } else {
            if (patch_ptr as usize).is_multiple_of(2) {
                (*(patch_ptr as *const AtomicU16))
                    .store(u16::from_le_bytes(GATE_PATCHED_JMP), Ordering::SeqCst);
            } else {
                std::ptr::write_unaligned(
                    patch_ptr.cast::<u16>().cast_mut(),
                    u16::from_le_bytes(GATE_PATCHED_JMP),
                );
            }
            if FlushInstructionCache(GetCurrentProcess(), patch_ptr.cast(), 2) == 0 {
                Err("instruction cache flush failed")
            } else {
                Ok(())
            }
        }
    };
    let mut restored = 0u32;
    // SAFETY: restores the original protection on the same live mapping.
    if unsafe { VirtualProtect(patch_ptr.cast(), 2, old_protect, &mut restored) } == 0 {
        return PatchOutcome::Rejected("could not restore gate page protection");
    }
    if let Err(why) = result {
        return PatchOutcome::Rejected(why);
    }

    PatchOutcome::Patched {
        rva: cand.rva,
        max_gen: cand.max_gen,
    }
}

pub(crate) fn is_dlssg_provider_path(full_path: &str, file_name: &str) -> bool {
    let file_name_lower = file_name.to_ascii_lowercase();
    if file_name_lower.starts_with("nvngx_dlssg") && file_name_lower.ends_with(".dll") {
        return true;
    }
    let full_path_lower = full_path.to_ascii_lowercase();
    (full_path_lower.contains("\\models\\dlssg\\") || full_path_lower.contains("/models/dlssg/"))
        && file_name_lower.ends_with(".bin")
}

/// Inspects loaded `nvngx_dlssg*.dll` and NVIDIA OTA DLSS-G `.bin` modules and patches the Ada
/// `ngx_mfg_gate` check when `enabled() && arch() == Arch::Ada` (never patches on `Blackwell` or
/// when an external unlocker DLL is loaded).
pub fn try_unlock_loaded_providers() {
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;
    use windows_sys::Win32::System::ProcessStatus::EnumProcessModules;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    if !enabled() || external_loaded() || winmm_proxy_loaded() || arch() != Arch::Ada {
        return;
    }

    // SAFETY: `GetCurrentProcess()` returns a pseudo-handle requiring no close.
    let process = unsafe { GetCurrentProcess() };
    let mut modules: Vec<HMODULE> = vec![std::ptr::null_mut(); 512];
    let mut needed = 0u32;
    loop {
        let cap_bytes = (modules.len() * size_of::<HMODULE>()) as u32;
        // SAFETY: `modules` is writable for `cap_bytes` bytes.
        if unsafe { EnumProcessModules(process, modules.as_mut_ptr(), cap_bytes, &mut needed) } == 0
        {
            return;
        }
        let count = (needed as usize) / size_of::<HMODULE>();
        if count <= modules.len() {
            modules.truncate(count);
            break;
        }
        modules.resize(count, std::ptr::null_mut());
    }

    let mut path_buf = [0u16; 1024];
    let mut verdicts = Vec::new();

    for module in modules {
        if module.is_null() {
            continue;
        }
        // SAFETY: `module` was returned by `EnumProcessModules`; `path_buf` is valid UTF-16 storage.
        let len =
            unsafe { GetModuleFileNameW(module, path_buf.as_mut_ptr(), path_buf.len() as u32) };
        if len == 0 || len as usize >= path_buf.len() {
            continue;
        }
        let full_path = String::from_utf16_lossy(&path_buf[..len as usize]);
        let file_name = full_path
            .rsplit(['\\', '/'])
            .next()
            .unwrap_or(full_path.as_str());
        if !is_dlssg_provider_path(&full_path, file_name) {
            continue;
        }

        // Keep the image mapped through the scan, patch and version read.
        use windows_sys::Win32::System::LibraryLoader::GetModuleHandleExW;
        let mut held = std::ptr::null_mut();
        // SAFETY: truncated paths are skipped, so the buffer has a terminator.
        if unsafe { GetModuleHandleExW(0, path_buf.as_ptr(), &mut held) } == 0 {
            continue;
        }
        let outcome = inspect_and_patch_module(held);
        let version = loaded_module_version(held);
        // SAFETY: balance the reference acquired by GetModuleHandleExW.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(held) };
        verdicts.push((version, ProviderVerdict::of(&outcome, version)));
        match outcome {
            PatchOutcome::Patched { rva, max_gen } => {
                tracing::info!(
                    module = %file_name,
                    rva = format_args!("{rva:#x}"),
                    max_x = max_gen + 1,
                    "MFG Unlocker: Ada ngx_mfg_gate patched"
                );
            }
            PatchOutcome::AlreadyPatched { max_gen } => {
                tracing::debug!(
                    module = %file_name,
                    max_x = max_gen + 1,
                    "MFG Unlocker: Ada ngx_mfg_gate already patched"
                );
            }
            PatchOutcome::GateMissing => {
                tracing::warn!(
                    module = %file_name,
                    version = ?version,
                    "MFG Unlocker: nvngx_dlssg lacks the known multi-frame gate"
                );
            }
            PatchOutcome::Rejected(why) => {
                tracing::warn!(
                    module = %file_name,
                    reason = why,
                    "MFG Unlocker: Ada ngx_mfg_gate validation rejected patch; holding safe cap"
                );
            }
        }
    }

    if let Some(summary) = summarize_providers(&verdicts) {
        GATE_MAX_GENERATED.store(summary.max_gen, Ordering::Release);
        GATE_MISSING.store(summary.missing, Ordering::Release);
        GATE_REJECTED.store(summary.rejected, Ordering::Release);
        GATE_PATCHED.store(summary.patched, Ordering::Release);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn effective_max_generated_with(
    native_most: u32,
    arch: Arch,
    enabled: bool,
    external: bool,
    gate_patched: bool,
    gate_missing: bool,
    gate_rejected: bool,
    gate_max: u32,
) -> u32 {
    if !enabled && !external {
        return native_most.clamp(1, 5);
    }
    match arch {
        Arch::Ada => {
            if external {
                5
            } else if gate_patched {
                gate_max.clamp(1, 5)
            } else if gate_missing || gate_rejected {
                1
            } else {
                native_most.clamp(1, 5)
            }
        }
        Arch::Blackwell => native_most.clamp(1, 5),
        Arch::AmpereTuring | Arch::Other => {
            if external {
                5
            } else {
                native_most.clamp(1, 5)
            }
        }
    }
}

/// Effective maximum generated frames per title frame (`1` = 2x, `5` = 6x).
pub fn effective_max_generated(native_most: u32) -> u32 {
    effective_max_generated_with(
        native_most,
        arch(),
        enabled(),
        external_loaded(),
        GATE_PATCHED.load(Ordering::Acquire),
        GATE_MISSING.load(Ordering::Acquire),
        GATE_REJECTED.load(Ordering::Acquire),
        GATE_MAX_GENERATED.load(Ordering::Acquire),
    )
}

pub(crate) fn status_note_with(
    arch: Arch,
    enabled: bool,
    external: bool,
    gate_patched: bool,
    gate_missing: bool,
    gate_rejected: bool,
    gate_max: u32,
) -> Option<String> {
    if !enabled && !external {
        return None;
    }
    if external {
        return Some("MFG Unlocker: external DLL active.".to_owned());
    }
    match arch {
        Arch::Ada => {
            if gate_patched {
                let max_x = gate_max.clamp(1, 5) + 1;
                Some(format!(
                    "Built-in MFG Unlocker active (Ada gate patched, up to {max_x}x)."
                ))
            } else if gate_rejected {
                Some(
                    "MFG Unlocker: Ada gate validation rejected patch (see log); held at safe cap"
                        .to_owned(),
                )
            } else if gate_missing {
                Some(
                    "MFG Unlocker: nvngx_dlssg.dll lacks multi-frame gate (update DLSS-G to 310.7+); held at 2x"
                        .to_owned(),
                )
            } else {
                Some("Built-in MFG Unlocker active (Ada).".to_owned())
            }
        }
        Arch::Blackwell => {
            Some("Built-in MFG Unlocker active (Blackwell native, up to 6x).".to_owned())
        }
        Arch::AmpereTuring => Some(
            "Built-in MFG Unlocker active (RTX 30/20 requires external mfg\\winmm.dll for DLSS-G)."
                .to_owned(),
        ),
        Arch::Other => Some("Built-in MFG Unlocker active.".to_owned()),
    }
}

/// Optional status note for the overlay menu explaining Ada hold, rejection, or active unlocker state.
pub fn status_note() -> Option<String> {
    status_note_with(
        arch(),
        enabled(),
        external_loaded(),
        GATE_PATCHED.load(Ordering::Acquire),
        GATE_MISSING.load(Ordering::Acquire),
        GATE_REJECTED.load(Ordering::Acquire),
        GATE_MAX_GENERATED.load(Ordering::Acquire),
    )
}

// Called only by the DLSS-G presenter, independently of the warp toggle.
// A provider can arrive after the first present. Bound the retries.
pub(super) fn on_dlss_present() {
    static DONE: AtomicBool = AtomicBool::new(false);
    static ATTEMPTS: AtomicU32 = AtomicU32::new(0);
    if DONE.load(Ordering::Acquire) {
        enforce_safe_cap();
        return;
    }
    let attempt = ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    if !matches!(attempt, 0 | 1 | 8 | 64) {
        return;
    }
    if attempt == 0 {
        let Some(host) = crate::host::host() else {
            return;
        };
        // SAFETY: the presenting host owns the live D3D12 device.
        set_device_adapter(unsafe { host.device.GetAdapterLuid() });
        set_external_loaded(
            crate::streamline::mfg_unlocker_resident() || loaded_proxy("MFGUnlocker.dll"),
        );
        set_winmm_proxy_loaded(loaded_proxy("winmm.dll"));
        let int8 =
            std::env::var("LARP_DLSS_INT8").is_ok_and(|v| !matches!(v.trim(), "" | "0" | "off"));
        if int8 || external_loaded() || winmm_proxy_loaded() || arch() != Arch::Ada || !enabled() {
            DONE.store(true, Ordering::Release);
            return;
        }
    }
    try_unlock_loaded_providers();
    enforce_safe_cap();
    if gate_patched()
        || GATE_MISSING.load(Ordering::Acquire)
        || GATE_REJECTED.load(Ordering::Acquire)
        || attempt == 64
    {
        DONE.store(true, Ordering::Release);
        tracing::info!(provider_limit = effective_max_generated(1) + 1, note = ?status_note(),
            "DLSS-G provider inspection complete; Streamline negotiates the presentation count");
    }
}

// This hook runs after Streamline selects this frame's count. A rejected
// gate can only lower the next request. Never increase the user's setting.
fn enforce_safe_cap() {
    if (GATE_REJECTED.load(Ordering::Acquire) || GATE_MISSING.load(Ordering::Acquire))
        && crate::dlssfg::generated_each() > 1
        && crate::dlssfg::dlss_wanted()
    {
        crate::dlssfg::ask(1);
    }
}

fn loaded_proxy(name: &str) -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    let wide: Vec<_> = name.encode_utf16().chain([0]).collect();
    let mut path = [0u16; 1024];
    // SAFETY: null-terminated name and a writable path buffer. No DLL is loaded.
    unsafe {
        let module = GetModuleHandleW(wide.as_ptr());
        if module.is_null() {
            return false;
        }
        if name != "winmm.dll" {
            return true;
        }
        let len = GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) as usize;
        let file = String::from_utf16_lossy(&path[..len]);
        !std::env::var("SystemRoot")
            .is_ok_and(|root| file.eq_ignore_ascii_case(&format!(r"{root}\System32\winmm.dll")))
    }
}

#[cfg(test)]
mod tests;
