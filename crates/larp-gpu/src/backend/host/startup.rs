//! Finding a card and making the host device.

use super::*;

// Retain the first initialization failure. Optional consumers may decline
// GPU work, but the title cannot run its mandatory texture readbacks.
pub(super) static HOST: OnceLock<Result<Host, String>> = OnceLock::new();

/// The host once made, `None` before or where making it failed (the stall
/// lease's card memory sample, `crate::stall`).
pub(crate) fn made_host() -> Option<&'static Host> {
    HOST.get().and_then(|r| r.as_ref().ok())
}

#[cfg(test)]
pub(crate) fn hardware_host_attempted() -> bool {
    HOST.get().is_some()
}

/// Offline translation may apply replacements without ever creating a GPU.
pub(crate) fn shadow_od() -> bool {
    HOST.get().and_then(|h| h.as_ref().ok()).is_some_and(|host| host.shadow_od)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HostUse {
    Gameplay,
    ShaderPreparation,
}

/// Offline commands own their process. Select the same device before probing
/// cache limits, without loading presentation plugins or their interposers.
pub(crate) fn offline_host() -> Result<&'static Host, &'static str> {
    host_for(HostUse::ShaderPreparation)
}

/// The host GPU, created on first use. Optional hooks can probe this.
pub(crate) fn host() -> Option<&'static Host> {
    host_for(HostUse::Gameplay).ok()
}

/// Called before starting title code, after the usual upscaler probes.
/// Reuse their device or original failure without retrying initialization.
pub fn require_gameplay_device() -> Result<(), &'static str> {
    host_for(HostUse::Gameplay)?;
    static PREWARMED: std::sync::Once = std::sync::Once::new();
    PREWARMED.call_once(|| {
        crate::query::prewarm(8);
        crate::detile_gpu::prewarm();
        crate::indirect::prewarm();
        crate::copyback::staged::prewarm();
        crate::allocators::prewarm();
    });
    Ok(())
}

/// The device being made on a thread of its own ([`make_device_ahead`]).
/// Dropping this waits until it is made or has failed: a start that ends for
/// another reason does not end the process while the driver is being set up.
#[must_use]
pub struct DeviceAhead(pub(super) Option<std::sync::mpsc::Receiver<()>>);

impl Drop for DeviceAhead {
    fn drop(&mut self) {
        if let Some(made) = &self.0 {
            // Nothing is sent: the thread's end of the channel goes.
            let _ = made.recv();
        }
    }
}

/// Begins to make the device while the caller readies the title: both take
/// seconds (Streamline's set-up alone more than three), and neither needs
/// the other. [`host`] and [`require_gameplay_device`] wait for a device
/// that is being made, and get the one failure if there is none. Call it
/// once the settings are loaded and the title's image and low addresses have
/// their places, which the driver's libraries could take.
/// `LARP_DEVICE_AHEAD=0`: the first caller that needs the device makes it.
pub fn make_device_ahead() -> DeviceAhead {
    if !crate::enabled_by_default("LARP_DEVICE_AHEAD") {
        return DeviceAhead(None);
    }
    let (making, made) = std::sync::mpsc::channel::<()>();
    let started = std::thread::Builder::new().name("larp-device".to_owned()).spawn(move || {
        {
            let _zone = larp_tracy::zone!("host device: made ahead");
            // A failure is kept, and stops the start in `require_gameplay_device`.
            let _ = host_for(HostUse::Gameplay);
        }
        drop(making);
        // Kept for the run, as the main thread is, which made the device
        // before: the driver's libraries were set up on this thread.
        loop {
            std::thread::park();
        }
    });
    match started {
        Ok(_) => DeviceAhead(Some(made)),
        Err(error) => {
            tracing::warn!(%error, "host device: no thread to make it ahead; the first caller makes it");
            DeviceAhead(None)
        }
    }
}

pub(super) struct DeviceFailure {
    pub(super) error: windows::core::Error,
    pub(super) missing_barriers: bool,
    /// Why the PC's cards are refused, before any device is made.
    pub(super) refused: Option<String>,
}

impl From<windows::core::Error> for DeviceFailure {
    fn from(error: windows::core::Error) -> Self {
        Self { error, missing_barriers: false, refused: None }
    }
}

impl DeviceFailure {
    // A bad process-wide Agility SDK configuration remains actionable even
    // if the next adapter fails a separate feature check. A usable adapter
    // still wins over any previous errors.
    pub(super) fn remember(self, last: &mut Option<Self>) {
        if !last.as_ref().is_some_and(|e| e.error.code().0 as u32 == 0x887e_0003) {
            *last = Some(self);
        }
    }

    pub(super) fn startup_message(&self) -> String {
        if let Some(refused) = &self.refused {
            return refused.clone();
        }
        match self.error.code().0 as u32 {
            0x887e_0003 => "The D3D12 SDK version configuration of the host exe is invalid. (0x887E0003)".into(),
            0x887a_0004 if self.missing_barriers =>
                "vikings-larp requires Direct3D 12 enhanced barriers (0x887A0004).".into(),
            code => format!("vikings-larp could not initialize Direct3D 12 (0x{code:08X})."),
        }
    }
}

pub(super) fn host_for(usage: HostUse) -> Result<&'static Host, &'static str> {
    initialize_once(&HOST, || {
        let host = create(usage)?;
        if usage == HostUse::Gameplay {
            sample_shadow_ram(false);
        }
        Ok(host)
    })
}

pub(super) fn initialize_once<T>(
    slot: &OnceLock<Result<T, String>>,
    initialize: impl FnOnce() -> Result<T, DeviceFailure>,
) -> Result<&T, &str> {
    slot.get_or_init(|| {
        initialize().map_err(|e| {
            let message = e.startup_message();
            tracing::error!(error = %e.error, "host device: no D3D12 device; command lists will not run: {message}");
            message
        })
    })
    .as_ref()
    .map_err(String::as_str)
}

#[cfg(test)]
pub(super) mod device_startup_tests {
    use super::*;

    fn failure(code: u32) -> DeviceFailure {
        windows::core::Error::from_hresult(windows::core::HRESULT(code as i32)).into()
    }

    #[test]
    fn optional_probe_cannot_hide_the_first_failure_or_retry_the_device() {
        let slot = OnceLock::<Result<(), String>>::new();
        assert!(initialize_once(&slot, || Err(failure(0x8000_4005))).ok().is_none());
        let required = initialize_once(&slot, || panic!("retried failed device creation"));
        assert_eq!(required, Err("vikings-larp could not initialize Direct3D 12 (0x80004005)."));
    }

    #[test]
    fn only_the_feature_check_diagnoses_missing_barriers() {
        let mut unsupported = failure(0x887a_0004);
        assert_eq!(unsupported.startup_message(), "vikings-larp could not initialize Direct3D 12 (0x887A0004).");
        unsupported.missing_barriers = true;
        assert_eq!(unsupported.startup_message(), "vikings-larp requires Direct3D 12 enhanced barriers (0x887A0004).");
        assert_eq!(
            failure(0x887e_0003).startup_message(),
            "The D3D12 SDK version configuration of the host exe is invalid. (0x887E0003)"
        );
    }

    #[test]
    fn a_failed_feature_query_is_not_an_unsupported_feature() {
        let failed = check_barrier_support(Err(failure(0x8000_4005).error)).err().unwrap();
        assert!(!failed.missing_barriers);
        assert_eq!(failed.error.code().0 as u32, 0x8000_4005);
        assert!(check_barrier_support(Ok(false)).err().unwrap().missing_barriers);
        assert!(check_barrier_support(Ok(true)).is_ok());
    }

    #[test]
    fn a_later_adapter_rejection_preserves_the_sdk_failure() {
        let mut last = None;
        for code in [0x8000_4005, 0x887e_0003, 0x887a_0004] {
            failure(code).remember(&mut last);
        }
        assert_eq!(last.unwrap().error.code().0 as u32, 0x887e_0003);
    }

    #[test]
    fn successful_optional_probe_reuses_the_device() {
        let slot = OnceLock::new();
        let probe = initialize_once(&slot, || Ok(42)).unwrap();
        let required = initialize_once(&slot, || panic!("created a second device")).unwrap();
        assert!(std::ptr::eq(probe, required));
    }

    #[test]
    fn a_caller_waits_for_a_device_being_made_on_another_thread_and_gets_its_result() {
        for (made, expected) in
            [(true, Ok(&42)), (false, Err("vikings-larp could not initialize Direct3D 12 (0x80004005)."))]
        {
            let slot = OnceLock::new();
            let (begun, begins) = std::sync::mpsc::channel();
            std::thread::scope(|threads| {
                threads.spawn(|| {
                    let _ = initialize_once(&slot, || {
                        begun.send(()).unwrap();
                        std::thread::sleep(std::time::Duration::from_millis(50));
                        if made { Ok(42) } else { Err(failure(0x8000_4005)) }
                    });
                });
                begins.recv().unwrap();
                assert!(slot.get().is_none(), "the device is still being made");
                assert_eq!(initialize_once(&slot, || panic!("made a second device")), expected);
            });
        }
    }

    #[test]
    fn a_start_that_ends_early_waits_for_the_device_being_made() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        let (making, made) = std::sync::mpsc::channel::<()>();
        let ready = AtomicBool::new(false);
        std::thread::scope(|threads| {
            threads.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(50));
                ready.store(true, Relaxed);
                drop(making);
            });
            drop(DeviceAhead(Some(made)));
            assert!(ready.load(Relaxed));
        });
        drop(DeviceAhead(None));
    }
}

/// What the program needs, as the launcher says it too.
pub(super) const REQUIREMENT: &str = "vikings-larp runs only on Windows with an NVIDIA graphics card";

pub(super) const NVIDIA: u32 = 0x10de;

/// Refuses Wine (its ntdll exports `wine_get_version`), whose D3D12 is not
/// the card driver's. Asked once at the start, before anything else is done.
pub fn refuse_wine() -> Result<(), String> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: plain lookups in ntdll, always loaded.
    let wine = unsafe {
        let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
    };
    refuse_wine_if(wine)
}

pub(super) fn refuse_wine_if(wine: bool) -> Result<(), String> {
    if wine { Err(format!("{REQUIREMENT}. Wine and Proton are not supported.")) } else { Ok(()) }
}

// Reject WARP even when a driver reports it without the software flag.
pub(super) fn hardware_adapter(desc: &DXGI_ADAPTER_DESC1) -> bool {
    desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0
        && (desc.VendorId, desc.DeviceId) != (0x1414, 0x8c)
}

pub(super) type SelectedDevice = (ID3D12Device, IDXGIAdapter1, DXGI_ADAPTER_DESC1);

/// NVIDIA's cards among `found`, in its order. A laptop also lists the
/// processor's own graphics, often first: those are passed over. Without
/// one, the refusal names the cards there are.
pub(super) fn nvidia_only<T>(found: Vec<(T, DXGI_ADAPTER_DESC1)>) -> Result<Vec<(T, DXGI_ADAPTER_DESC1)>, String> {
    let (cards, others): (Vec<_>, Vec<_>) =
        found.into_iter().filter(|(_, desc)| hardware_adapter(desc)).partition(|(_, desc)| desc.VendorId == NVIDIA);
    if !cards.is_empty() {
        return Ok(cards);
    }
    let mut names: Vec<String> = Vec::new();
    for (_, desc) in &others {
        let name = String::from_utf16_lossy(&desc.Description);
        let name = name.trim_end_matches('\0').trim();
        let name = if name.is_empty() { format!("a card of vendor {:#06x}", desc.VendorId) } else { name.to_owned() };
        if !names.contains(&name) {
            names.push(name);
        }
    }
    let names = if names.is_empty() { "no graphics card".to_owned() } else { names.join(", ") };
    Err(format!("{REQUIREMENT}. Found: {names}."))
}

/// NVIDIA's cards in the launcher's high-performance ordering. Older DXGI
/// only provides EnumAdapters1, in display order: the most memory first there.
pub(super) fn nvidia_adapters() -> Result<Vec<(IDXGIAdapter1, DXGI_ADAPTER_DESC1)>, DeviceFailure> {
    // SAFETY: each interface and descriptor is returned by this factory.
    let factory = unsafe { CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))? };
    let preferred = factory.cast::<IDXGIFactory6>().ok();
    let enumerate = |high: bool| {
        (0..)
            .map_while(|index| unsafe {
                if let Some(f) = preferred.as_ref().filter(|_| high) {
                    f.EnumAdapterByGpuPreference::<IDXGIAdapter1>(index, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE).ok()
                } else {
                    factory.EnumAdapters1(index).ok()
                }
            })
            .filter_map(|adapter| {
                // SAFETY: a live adapter from the enumeration above.
                let desc = unsafe { adapter.GetDesc1() }.ok()?;
                Some((adapter, desc))
            })
            .collect::<Vec<_>>()
    };
    let by_preference = if preferred.is_some() { nvidia_only(enumerate(true)).ok() } else { None };
    by_preference
        .map_or_else(
            || {
                let mut adapters = enumerate(false);
                adapters.sort_by_key(|(_, desc)| std::cmp::Reverse(desc.DedicatedVideoMemory));
                nvidia_only(adapters)
            },
            Ok,
        )
        .map_err(|refused| DeviceFailure {
            error: windows::core::Error::new(DXGI_ERROR_UNSUPPORTED, "no NVIDIA adapter"),
            missing_barriers: false,
            refused: Some(refused),
        })
}

/// The first NVIDIA card that passes the checks.
pub(super) fn select_device(usage: HostUse) -> Result<SelectedDevice, DeviceFailure> {
    crate::kernelcalls::install();
    let mut last_error = None;
    for (adapter, desc) in nvidia_adapters()? {
        match checked_device(&adapter, usage) {
            Ok(device) => return Ok((device, adapter, desc)),
            Err(error) => {
                tracing::warn!(vendor = desc.VendorId, device = desc.DeviceId, error = %error.error, "host device: skipping unsupported adapter");
                error.remember(&mut last_error);
            }
        }
    }
    Err(last_error.unwrap_or_else(|| windows::core::Error::new(DXGI_ERROR_UNSUPPORTED, "no D3D12 hardware adapter").into()))
}

/// A device of its own on the NVIDIA card a run would take, without the
/// process-wide host, driver profile, NGX or Streamline.
#[cfg(test)]
pub(crate) fn test_device() -> windows::core::Result<ID3D12Device> {
    let (adapter, _) = nvidia_adapters().map_err(|e| e.error)?.swap_remove(0);
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: a live adapter and an out pointer of ours.
    unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)? };
    device.ok_or_else(windows::core::Error::empty)
}

#[cfg(test)]
pub(super) mod supported_card_tests {
    use super::*;

    const AMD: u32 = 0x1002;
    const INTEL: u32 = 0x8086;

    fn card(vendor: u32, name: &str) -> (u32, DXGI_ADAPTER_DESC1) {
        let mut desc = DXGI_ADAPTER_DESC1 { VendorId: vendor, ..Default::default() };
        for (to, from) in desc.Description.iter_mut().zip(name.encode_utf16()) {
            *to = from;
        }
        (vendor, desc)
    }

    fn software(vendor: u32) -> (u32, DXGI_ADAPTER_DESC1) {
        let (id, mut desc) = card(vendor, "Software");
        desc.Flags = DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32;
        (id, desc)
    }

    /// WARP as some systems list it: without the flag.
    fn warp() -> (u32, DXGI_ADAPTER_DESC1) {
        let (id, mut desc) = card(0x1414, "Microsoft Basic Render Driver");
        desc.DeviceId = 0x8c;
        (id, desc)
    }

    fn picked(found: Vec<(u32, DXGI_ADAPTER_DESC1)>) -> Result<Vec<u32>, String> {
        nvidia_only(found).map(|cards| cards.into_iter().map(|(vendor, _)| vendor).collect())
    }

    #[test]
    fn only_nvidia_cards_are_considered_wherever_they_are_listed() {
        let nvidia = card(NVIDIA, "NVIDIA GeForce RTX 4060");
        let radeon = card(AMD, "AMD Radeon(TM) Graphics");
        let uhd = card(INTEL, "Intel(R) UHD Graphics");
        assert_eq!(picked(vec![nvidia]), Ok(vec![NVIDIA]));
        assert_eq!(picked(vec![radeon, nvidia]), Ok(vec![NVIDIA]));
        assert_eq!(picked(vec![uhd, nvidia]), Ok(vec![NVIDIA]));
        assert_eq!(picked(vec![uhd, radeon, warp(), nvidia, radeon]), Ok(vec![NVIDIA]));
        assert_eq!(picked(vec![nvidia, nvidia]), Ok(vec![NVIDIA, NVIDIA]));
    }

    #[test]
    fn a_pc_without_an_nvidia_card_is_refused_with_the_cards_it_has() {
        let radeon = card(AMD, "AMD Radeon RX 7900 XTX");
        let uhd = card(INTEL, "Intel(R) UHD Graphics");
        let refusal = |found: &str| Err(format!("{REQUIREMENT}. Found: {found}."));
        assert_eq!(picked(vec![radeon]), refusal("AMD Radeon RX 7900 XTX"));
        assert_eq!(picked(vec![uhd]), refusal("Intel(R) UHD Graphics"));
        assert_eq!(picked(vec![uhd, radeon, uhd]), refusal("Intel(R) UHD Graphics, AMD Radeon RX 7900 XTX"));
        assert_eq!(picked(vec![card(AMD, "")]), refusal("a card of vendor 0x1002"));
        assert_eq!(picked(vec![software(NVIDIA), warp()]), refusal("no graphics card"));
        assert_eq!(picked(vec![]), refusal("no graphics card"));
    }

    #[test]
    fn a_refused_card_is_the_message_of_the_failed_start() {
        let slot = OnceLock::<Result<(), String>>::new();
        let refused = nvidia_only(vec![card(AMD, "AMD Radeon RX 7900 XTX")]).unwrap_err();
        let failure = DeviceFailure {
            error: DXGI_ERROR_UNSUPPORTED.into(),
            missing_barriers: false,
            refused: Some(refused.clone()),
        };
        assert_eq!(initialize_once(&slot, || Err(failure)), Err(refused.as_str()));
    }

    #[test]
    fn wine_is_refused() {
        assert_eq!(refuse_wine_if(true), Err(format!("{REQUIREMENT}. Wine and Proton are not supported.")));
        assert_eq!(refuse_wine_if(false), Ok(()));
        assert_eq!(refuse_wine(), Ok(()), "the tests run on Windows");
    }
}

pub(super) fn checked_device(
    adapter: &IDXGIAdapter1,
    usage: HostUse,
) -> Result<ID3D12Device, DeviceFailure> {
    // NVIDIA's interposers and profile must be ready before its device.
    static PREPARE: std::sync::Once = std::sync::Once::new();
    PREPARE.call_once(|| {
        if usage == HostUse::Gameplay {
            crate::streamline::load_mfg_unlocker();
            crate::streamline::load_dlss_int8();
        }
        #[cfg(feature = "aftermath")]
        crate::aftermath::enable();
        crate::nvprofile::apply();
    });
    // SAFETY: a hardware adapter and feature buffers of the indicated sizes.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
            .inspect_err(|error| tracing::warn!(%error, "host device: D3D12CreateDevice failed"))?;
        let device = device.ok_or_else(windows::core::Error::empty)?;
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
        device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut sm).cast(), size_of_val(&sm) as u32)
            .inspect_err(|error| tracing::warn!(%error, "host device: shader model query failed"))?;
        if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
            return Err(windows::core::Error::new(DXGI_ERROR_UNSUPPORTED, "host device requires Shader Model 6.6").into());
        }
        enhanced_barriers(&device)?;
        Ok(device)
    }
}

#[test]
#[ignore = "requires a D3D12 device with WriteBufferImmediate"]
pub(super) fn indirect_budget_only_maps_counters_for_diagnostics() {
    let device = host().expect("D3D12 host");
    let list = device.new_list().expect("open list");
    let submit = || {
        let queue = crate::queues::GRAPHICS;
        let previous = device.signalled[queue].load(Ordering::Acquire);
        device.execute(&[&list]);
        // SAFETY: this host keeps its fence alive. execute waits for this list.
        let completed = unsafe { device.fences[queue].GetCompletedValue() };
        assert_ne!(completed, u64::MAX, "device removed");
        assert!(completed > previous, "the budget commands did not execute");
    };
    let address = list.budget_with_notes(false).expect("GPU budget");
    assert_ne!(address, 0);
    assert!(matches!(list.card_budget.get(), Some(Some(_))));
    assert_eq!(list.budget_with_notes(false), Some(address));
    assert!(list.deferred().budget_zeroed);
    assert!(list.budget.get().is_none());
    list.close();
    submit();
    submit(); // Each execution has to start in COMMON and clear the budget.
    list.reset();
    assert!(!list.deferred().budget_zeroed);
    assert_eq!(list.budget_with_notes(false), Some(address));
    assert!(list.budget.get().is_none());
    list.close();
    submit();
    list.reset();
    assert_eq!(list.budget_with_notes(true), Some(address));
    assert!(matches!(list.budget.get(), Some(Some(_))));
    assert!(list.deferred().budget_zeroed);
    list.close();
    submit();
}

#[test]
#[ignore = "requires a D3D12 device with WriteBufferImmediate"]
pub(super) fn indirect_budget_zeroed_at_close_primes_a_barrier_free_next_recording() {
    use crate::bubbles::{BUDGET_WORDS, STATE_COMMON, STATE_UAV};
    crate::bubbles::with_budget_zero_at_close(true, || {
        let device = host().expect("D3D12 host");
        let list = device.new_list().expect("open list");
        let (probe, data) = device.shared_buffer(Pool::Bind, 256).expect("probe buffer");
        // First use: zeroed at the start, as without the switch.
        let address = list.budget_with_notes(false).expect("GPU budget");
        let card = list.card_budget.get().cloned().flatten().expect("card budget");
        assert_eq!(list.deferred().budget_state, STATE_UAV);
        // A clamp's charge: something in every word.
        let charge: [D3D12_WRITEBUFFERIMMEDIATE_PARAMETER; BUDGET_WORDS] =
            std::array::from_fn(|word| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: address + (word * size_of::<u32>()) as u64,
                Value: 0xBAD0_0000 | word as u32,
            });
        let list2 = list.list.cast::<ID3D12GraphicsCommandList2>().expect("WriteBufferImmediate");
        // SAFETY: an open list; the list's own budget buffer.
        unsafe {
            let (uav, dest) = (D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            list.list.ResourceBarrier(&[transition(&card, uav, dest)]);
            list2.WriteBufferImmediate(charge.len() as u32, charge.as_ptr(), None);
            list.list.ResourceBarrier(&[transition(&card, dest, uav)]);
        }
        list.note_gpu_work();
        list.budget_charged();
        list.close();
        assert!(list.card_budget_zero_at_close.load(Ordering::Relaxed));
        device.execute(&[&list]);
        assert!(list.card_budget_primed.load(Ordering::Relaxed));
        // The next recording records no zeroing: the words are as the close left them.
        list.reset();
        assert_eq!(list.budget_with_notes(false), Some(address));
        assert!(list.deferred().budget_zeroed);
        assert_eq!(list.deferred().budget_state, STATE_COMMON);
        // SAFETY: an open list; both buffers live and promoted from common.
        unsafe { list.list.CopyBufferRegion(&probe, 0, &card, 0, (BUDGET_WORDS * size_of::<u32>()) as u64) };
        list.note_gpu_work();
        list.close();
        device.execute(&[&list]);
        // SAFETY: the mapped probe, written by the finished submission.
        let words: Vec<u32> = (0..BUDGET_WORDS).map(|w| unsafe { data.cast::<u32>().add(w).read_volatile() }).collect();
        assert_eq!(words, [0; BUDGET_WORDS]);
        // An uncharged primed recording keeps the list primed.
        assert!(list.card_budget_primed.load(Ordering::Relaxed));
    });
}

#[test]
#[ignore = "requires a D3D12 device"]
pub(super) fn open_side_joins_a_parked_close_and_reopens() {
    let list = host().expect("D3D12 host").new_list().expect("open list");
    list.prepare_close();
    PENDING_CLOSES.fetch_add(1, Ordering::Relaxed);
    *list.close_state() = closing::State::Parked;
    assert!(list.pending_close());
    list.close_parked_async();
    assert!(!list.pending_close());
    list.open_side(LEASE_LIST, &list.list).expect("reopen");
    assert!(matches!(*list.close_state(), closing::State::Open));
    list.close();
    assert!(matches!(*list.close_state(), closing::State::Closed));
    list.release();
}

/// Whether the selected adapter is an NVIDIA Blackwell GPU (RTX 50-series or
/// Blackwell Pro/Workstation, excluding Ada/Quadro RTX 5000).
pub(super) fn is_blackwell_adapter(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    let mut words = name.split_ascii_whitespace();
    words.clone().any(|word| word == "BLACKWELL")
        || (!words.clone().any(|word| matches!(word, "ADA" | "QUADRO"))
            && words.any(|word| word == "RTX")
            && words.next().is_some_and(|model| {
                let digits = model.strip_suffix("TI").or_else(|| model.strip_suffix('D')).unwrap_or(model);
                matches!(digits.as_bytes(), [b'5', b'0', b'1'..=b'9', b'0'..=b'9'])
            }))
}

/// Whether `SetBackgroundProcessingMode(DISABLE_BACKGROUND_WORK)` should be
/// requested: yes, unless `LARP_D3D_BG_WORK=1|on|true|yes` keeps background
/// work enabled.
pub(super) fn disable_d3d_bg_work(asked: Option<&str>) -> bool {
    !asked.is_some_and(|v| ["1", "on", "true", "yes"].iter().any(|k| v.trim().eq_ignore_ascii_case(k)))
}

#[cfg(test)]
#[test]
pub(super) fn blackwell_detection_and_d3d_bg_work_default() {
    assert!(is_blackwell_adapter("NVIDIA GeForce RTX 5090"));
    assert!(is_blackwell_adapter("NVIDIA GeForce RTX 5080"));
    assert!(is_blackwell_adapter("NVIDIA GeForce RTX 5070 Ti"));
    assert!(is_blackwell_adapter("NVIDIA GeForce RTX 5090D"));
    assert!(is_blackwell_adapter("NVIDIA RTX PRO 6000 Blackwell"));
    assert!(!is_blackwell_adapter("NVIDIA GeForce RTX 4090"));
    assert!(!is_blackwell_adapter("NVIDIA RTX 5000 Ada Generation"));
    assert!(!is_blackwell_adapter("NVIDIA Quadro RTX 5000"));

    for keep in ["1", "on", "TRUE", " yes "] {
        assert!(!disable_d3d_bg_work(Some(keep)));
    }
    for disable in [None, Some(""), Some("0"), Some("off"), Some("FALSE"), Some(" no "), Some("fixed")] {
        assert!(disable_d3d_bg_work(disable));
    }
}

pub(super) fn create(usage: HostUse) -> Result<Host, DeviceFailure> {
    // Before the device: PIX's capture libraries hook its making.
    crate::pix::load();
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer under its switch, in every build: a fault that
        // shows only at a release build's frame times is looked for there.
        let debug = std::env::var_os("LARP_D3D12_DEBUG").is_some();
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "D3D12 debug layer: not available (LARP_D3D12_DEBUG)"),
            }
            // GPU-based validation (`LARP_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if std::env::var_os("LARP_D3D12_GBV").is_some()
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::debug!("D3D12 debug layer: GPU-based validation on (LARP_D3D12_GBV)");
            }
        }
        // Device-removed data (the command that faulted, the faulting
        // address), read when the device is removed. Said in the log either
        // way it goes, so a crash report shows whether it was on.
        if dred_hw_on() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            match D3D12GetDebugInterface(&mut dred).map(|()| dred) {
                Ok(Some(dred)) => {
                    dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    tracing::info!(
                        "device-removed data (DRED) on (LARP_D3D12_DRED): auto-breadcrumbs and page faults \
                         are recorded for a GPU crash's report, at a little GPU and CPU time"
                    );
                }
                Ok(None) => tracing::warn!(
                    "device-removed data (DRED): this D3D12 gave no settings (LARP_D3D12_DRED); a GPU crash's \
                     report will have no breadcrumbs or faulting address"
                ),
                Err(e) => tracing::warn!(
                    error = %e,
                    "device-removed data (DRED): not available from this D3D12 (LARP_D3D12_DRED); a GPU \
                     crash's report will have no breadcrumbs or faulting address"
                ),
            }
        }
        let (device, selected, desc) = select_device(usage)?;
        let adapter = selected.cast::<IDXGIAdapter3>().ok();
        // Set before any worker, heap probe, or translation cache key is made.
        larp_shader::emit::set_host_nvidia(true);
        let description = String::from_utf16_lossy(&desc.Description);
        let name = description.trim_end_matches('\0');
        let blackwell = is_blackwell_adapter(name);
        larp_shader::emit::set_host_blackwell(blackwell);
        let shadow_od = crate::shader_replace::needs_shadow_od(name, || {
            selected.CheckInterfaceSupport(&IDXGIDevice::IID).ok().map(|v| v as u64)
        });
        tracing::info!(
            name,
            vendor = format_args!("{:#06x}", desc.VendorId),
            device = format_args!("{:#06x}", desc.DeviceId),
            vram_mib = desc.DedicatedVideoMemory >> 20,
            blackwell,
            "host device: selected hardware adapter"
        );
        if usage == HostUse::Gameplay {
            crate::streamline::init(&device);
        }
        #[cfg(feature = "aftermath")]
        crate::aftermath::initialize(&device);
        // The runtime's background work (the driver compiling shaders again
        // on the "D3D Background Thread"s, for minutes after pipelines were
        // made or loaded) is left as it is: while those threads ran, the
        // same shot took 1,000-1,200 ms a frame, and 830-950 ms from the
        // moment they stopped (one run), but whether
        // the card is slower with the shaders it then keeps is not known.
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            tracing::info!(min = o1.WaveLaneCountMin, max = o1.WaveLaneCountMax, "host device: wave lanes");
            larp_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
        }
        let mut o4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, (&raw mut o4).cast(), size_of_val(&o4) as u32)
            .is_ok()
        {
            let native_16 = o4.Native16BitShaderOpsSupported.as_bool();
            tracing::info!(native_16, "host device: native 16-bit shader ops");
            larp_shader::emit::set_host_native_16bit(native_16);
        }
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let compute: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: crate::queues::compute_type(),
            ..Default::default()
        })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let compute_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let copy_queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COPY,
            ..Default::default()
        })?;
        let copy_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let tiles_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        if larp_shader::emit::host_float_bits() != 0 {
            tracing::info!(
                bits = larp_shader::emit::host_float_bits(),
                "NVIDIA float forms enabled (LARP_HOST_FLOAT: FMax/FMin, med3 clamp, legacy_mul)"
            );
        }
        tracing::info!("host device: D3D12 device made");
        // Before anything else has a static sampler (larpcity/larp #1858 + #3431).
        crate::pipeline::samplers::prime(&device);
        // Disable D3D12 / driver background shader recompilation ("D3D Background Thread"s)
        // by default (adapted from larp-more-better v0.6.3, GPL-3.0-or-later):
        // on CPU-bound frames, NVIDIA's background compiler threads burn 15-35% CPU across
        // 3-6 cores mid-play. Explicit `LARP_D3D_BG_WORK=1` keeps background work enabled.
        // `fixed` asks for the mode beyond it: no recompilation of any kind, in the
        // background or on the thread that binds.
        let asked = std::env::var("LARP_D3D_BG_WORK").ok();
        if disable_d3d_bg_work(asked.as_deref()) {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_PROFILING_BY_SYSTEM,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL, ID3D12Device6,
            };
            let mode = match asked.as_deref().map(str::trim) {
                Some("fixed") => D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_PROFILING_BY_SYSTEM,
                _ => D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
            };
            if let Ok(dev6) = device.cast::<ID3D12Device6>() {
                match dev6.SetBackgroundProcessingMode(
                    mode,
                    D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                    None,
                    None,
                ) {
                    Ok(()) => tracing::info!(
                        mode = mode.0,
                        "host device: D3D12 background shader recompilation disabled (SetBackgroundProcessingMode)"
                    ),
                    Err(e) => tracing::info!(
                        error = %e,
                        "host device: SetBackgroundProcessingMode(DISABLE_BACKGROUND_WORK) refused (Windows Developer Mode required)"
                    ),
                }
            }
        }
        Ok(Host {
            device,
            queues: [queue, compute],
            fences: [fence, compute_fence],
            submitted: Mutex::new([0; 2]),
            completed: Default::default(),
            signalled: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            waited: Mutex::new([0; 2]),
            ordered: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            sends_made: std::sync::atomic::AtomicBool::new(false),
            sends_at: std::sync::atomic::AtomicU64::new(0),
            copy_queue,
            copy_fence,
            copy_sent: std::sync::atomic::AtomicU64::new(0),
            copy_waited: Mutex::default(),
            tiles_fence,
            tiles_sent: std::sync::atomic::AtomicU64::new(0),
            tiles_waited: std::sync::atomic::AtomicU64::new(0),
            event,
            rtv_size,
            dsv_size,
            messages,
            presenter: Mutex::new(None),
            adapter,
            shadow_od,
        })
    }
}
