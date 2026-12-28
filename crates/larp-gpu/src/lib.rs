//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(not(all(windows, target_arch = "x86_64")))]
compile_error!("vikings-larp is made for 64-bit Windows on x86-64 only");

mod api;
mod backend;
mod title_memory;
mod card_memory;
mod buffers;
mod textures;
mod drawing;
mod raytracing;
mod upscaling;
mod presentation;
mod diagnostics;

// Every module keeps its short path (`crate::<module>`), whatever its folder.
pub use api::{
    console, descriptor, device, dxgi, fence, list, object, query, queue, resource, root, rootsize,
    signature,
};
pub use backend::nvprofile;
pub(crate) use backend::{
    allocators, barriers, cache_space, drivercache, host, nvapi, perf_flags, queues, renderopt,
    safecopy, submitahead, vendor, w4,
};
pub use title_memory::{pager, pieces, regions, streamed, wcdemand, wcheap};
pub(crate) use title_memory::{finals, memory, titleviews, watch};
pub use card_memory::cardmem;
pub(crate) use card_memory::{
    card_pool, copyslab, depthmem, directslab, heaps, hostmem, ownedslab, poolheap, ramtrim, refill,
    residency, sparse, staging, texheap, texslab,
};
pub use buffers::{copyback, heapfeed, slotfree, tablefill};
pub(crate) use buffers::{
    bufahead, bufobj, byteviews, fillclose, hairtables, halves, heapahead, shadow,
};
pub use textures::{mips, texevents, texture_policy};
pub(crate) use textures::{
    coldtargets, depthahead, detile_gpu, formatviews, keptagain, mip_bias, sampler, texture,
    untile_sw4kb,
};
pub(crate) use drawing::{bubbles, cullfirst, draw, indirect, primitive, uber_guard, viking_drop};
pub use raytracing::{bvh, rrraw};
pub(crate) use raytracing::{raw_shadows, rrdecode, rrhit, rt};
pub use upscaling::{dlss, rr, sharpen};
pub use presentation::{dlssfg, frame, framewaits, framewarp, hdr, overlay, reflex, streamline};
pub(crate) use presentation::{cardawake, hudless, pacing, planes, tickhold, tonemap};
pub use diagnostics::{abtest, capture, cardzones, cutlog};
pub(crate) use diagnostics::{
    again, askwhy, culltrace, kernelcalls, made, pix, rtmiss, shown, shows, stall, submitzones,
    uber_dump, vmcalls,
};
#[cfg(feature = "aftermath")]
pub(crate) use diagnostics::aftermath;
#[cfg(feature = "diagnostics")]
pub use diagnostics::{passrec, tableslots};
#[cfg(feature = "diagnostics")]
pub(crate) use diagnostics::{
    constcheck, copystat, loopreport, nullviews, passes, pickwatch, skinstat, texlevels, writers,
};
#[cfg(test)]
pub(crate) use diagnostics::testwarp;

/// Beer RR: whether the title's reflections run at full render resolution.
pub use rrhit::set_full_res_reflections;
/// The diagnostics build's counting allocator, for the binary to wrap its
/// own in.
#[cfg(feature = "diagnostics")]
pub use copystat::Counting;
pub mod pipeline;
pub mod shader_cache;
pub mod shader_links;
pub mod shader_replace;
#[cfg(feature = "diagnostics")]
pub use stall::ticks;
pub(crate) mod uber_spec;

pub use draw::world_drawn_for;
pub use host::{
    DeviceAhead, alt_enter, ask_display_mode, closes_game_window, disable_ime, display_mode_status, make_device_ahead,
    mesh_shader_support, on_background_thread,
    on_every_report, on_failure, on_frame_thread, on_report, on_window_gone, on_window_input,
    refuse_wine, require_gameplay_device, set_frame_threads, window_input,
};
pub use hostmem::title_wc_heap;
pub use titleviews::title_memory_view;
/// For the runtime's changes of mapping (`larp-hle` xmem): `f`, a call
/// that maps (`unmap` false) or takes away (true) a view of title memory,
/// timed with our own memory-map calls in diagnostics builds.
pub fn mapping_call<T>(unmap: bool, f: impl FnOnce() -> T) -> T {
    let _zone = if unmap {
        larp_tracy::zone!("title memory: unmap a view")
    } else {
        larp_tracy::zone!("title memory: map a view")
    };
    vmcalls::timed(f, |_| if unmap { vmcalls::Vm::Unmap } else { vmcalls::Vm::Map })
}
/// The runtime's memory-map calls other than mapping a view into a
/// placeholder and taking one away ([`mapping_call`]).
#[derive(Clone, Copy)]
pub enum MappingCall {
    /// Splitting a placeholder around a range before mapping a view there,
    /// or joining the placeholders a range lies over.
    Split,
}
/// For the runtime's other memory-map calls: `f`, a call of kind `kind`,
/// timed with our own memory-map calls in diagnostics builds; `ok` says
/// whether it did what it was asked (a split that failed is counted apart).
pub fn mapping_call_of<T>(kind: MappingCall, f: impl FnOnce() -> T, ok: impl FnOnce(&T) -> bool) -> T {
    let _zone = match kind {
        MappingCall::Split => larp_tracy::zone!("title memory: split a placeholder"),
    };
    vmcalls::timed(f, |r| match kind {
        MappingCall::Split if ok(r) => vmcalls::Vm::Split,
        MappingCall::Split => vmcalls::Vm::SplitFailed,
    })
}
/// Diagnostics, for the runtime's changes of mapping: counts `n` under
/// `what` (0 scattered mappings, 1 their pages, 2 their runs of addresses
/// that follow one another, 3 pages mapped where they are shown already,
/// 4 placeholder splits not made as the range was known to be one
/// placeholder, 5 of those mappings failing all the same).
pub fn mapping_note(what: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_note(what, n);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (what, n);
}
/// Where a change of title memory's mapping comes from ([`mapping_change`]).
#[derive(Clone, Copy)]
pub enum MappingOrigin {
    /// `XMemMapPhysicalPages` called by `XMemMapPhysicalPagesScatter`, page
    /// by page.
    Scatter,
    /// `XMemMapPhysicalPages` called by the title, returning to `at`; the
    /// title's image is at `image` (0 unknown).
    Title { at: usize, image: usize },
}
/// Diagnostics: one change of title memory's mapping from `origin`, mapping
/// (`map`) or clearing `pages` pages.
pub fn mapping_change(origin: MappingOrigin, map: bool, pages: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_change(origin, map, pages);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (origin, map, pages);
}
pub use watch::{
    ViewShort, kernel_write_begins, kernel_wrote, title_memory_mapped, title_memory_reading, title_memory_remapped,
    title_memory_refreshed, title_memory_remapping,
    title_memory_view_again, title_memory_view_call, title_memory_view_cut, title_memory_view_short,
};

fn enabled_by_default(name: &str) -> bool {
    !std::env::var(name).is_ok_and(|value| {
        let value = value.trim();
        value == "0" || value.eq_ignore_ascii_case("off")
    })
}

/// A default-on runtime optimization: on unless `name` is `0`, `off`, `false`
/// or `no`. Callers cache it at their call site.
pub(crate) fn optimization(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Counts one more failure of a kind in `times`. Its number when it is one
/// to say, the 1st, 2nd, 4th, 8th ...: a log then tells how often it
/// happened with a few lines.
pub(crate) fn nth_said(times: &std::sync::atomic::AtomicU64) -> Option<u64> {
    let nth = times.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    nth.is_power_of_two().then_some(nth)
}

#[cfg(test)]
#[test]
fn a_failure_is_said_at_each_doubling_of_its_count() {
    let times = std::sync::atomic::AtomicU64::new(0);
    let said: Vec<u64> = (0..20).filter_map(|_| nth_said(&times)).collect();
    assert_eq!(said, [1, 2, 4, 8, 16]);
}
