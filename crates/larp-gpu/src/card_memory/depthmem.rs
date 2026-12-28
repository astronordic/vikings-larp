//! The card memory NVIDIA's driver keeps for each depth texture, taken soon
//! after the texture is made.
//!
//! The driver asks the graphics kernel for it when a list first clears the
//! texture or draws into it: on the thread that records the list, inside the
//! driver's own lock (621.14). In 12 of 15 runs of one scene there were 64 such
//! calls, with and without neural rendering and frame generation, though the
//! scene clears the same textures in every frame; 40 of them came ten seconds
//! and more after the textures were made. Most take 0.1 ms, the longest took
//! 39, and whoever needs the driver waits with it. The title makes some 300
//! depth textures in the first frame of its world, and first uses some of them
//! only while playing.
//!
//! With `LARP_DEPTH_MEMORY_AHEAD=1` a thread of its own clears each new depth
//! texture on a list that is never sent: the driver takes the memory as it
//! records, and nothing is written on the card. It begins once no more are made
//! for a moment ([`QUIET`]): the thread that makes those 300 needs the driver
//! for each. One the title lets go of before its turn is gone, and without
//! [`ROOM`] on the card the rest is left to its first use, as before.

use std::sync::{Arc, OnceLock, Weak, mpsc};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use crate::cardmem::Figures;
use crate::resource::HostTexture;

/// A new depth texture, and the depth and stencil the title clears it to.
struct Made {
    copy: Weak<HostTexture>,
    depth: f32,
    stencil: u8,
}

/// Takes note of `copy`, a title's depth texture just made with the clear
/// value `clear` (format, depth, stencil).
pub(crate) fn made(copy: &Arc<HostTexture>, clear: Option<[u32; 5]>) {
    static WORKER: OnceLock<Option<mpsc::Sender<Made>>> = OnceLock::new();
    let worker = WORKER.get_or_init(|| {
        if !crate::renderopt::enabled("LARP_DEPTH_MEMORY_AHEAD") {
            return None;
        }
        let host = crate::host::host()?;
        let (tx, rx) = mpsc::channel();
        let work = move || {
            if let Err(error) = work(&host.device, &rx) {
                tracing::warn!(%error, "depth textures' memory: none is taken ahead from here on");
            }
        };
        std::thread::Builder::new().name("larp-depth-memory".into()).spawn(work).ok().map(|_| tx)
    });
    if let Some(worker) = worker {
        let [_, depth, stencil, ..] = clear.unwrap_or_default();
        let _ = worker.send(Made { copy: Arc::downgrade(copy), depth: f32::from_bits(depth), stencil: stencil as u8 });
    }
}

/// The title makes no more depth textures for now when it made none for this
/// long; [`LONGEST`] is the most that is waited for it.
const QUIET: Duration = Duration::from_millis(250);
const LONGEST: Duration = Duration::from_secs(5);
/// The pause behind each texture, for the threads that need the driver.
const PAUSE: Duration = Duration::from_millis(4);
/// What has to be free on the card for the next one: some of them the title
/// may never use, and its other textures need the memory more.
const ROOM: u64 = 1 << 30;

fn work(device: &ID3D12Device, made: &mpsc::Receiver<Made>) -> windows::core::Result<()> {
    let scratch = Scratch::new(device)?;
    while let Some(textures) = batch(made, QUIET, LONGEST) {
        let (mut cleared, mut all, mut longest) = (0u32, Duration::ZERO, Duration::ZERO);
        for made in &textures {
            if !room_soon() {
                break;
            }
            let Some(copy) = made.copy.upgrade() else { continue };
            let from = Instant::now();
            scratch.clear(&copy.texture, made.depth, made.stencil)?;
            let took = from.elapsed();
            drop(copy);
            (cleared, all, longest) = (cleared + 1, all + took, longest.max(took));
            std::thread::sleep(PAUSE);
        }
        tracing::info!(
            textures = textures.len(),
            cleared,
            ms = all.as_secs_f64() * 1e3,
            longest_ms = longest.as_secs_f64() * 1e3,
            "depth textures: the driver has taken its memory for them ahead (LARP_DEPTH_MEMORY_AHEAD)"
        );
    }
    Ok(())
}

/// What is sent from now until nothing is for `quiet`, or for `longest` at
/// most; none at the end.
fn batch<T>(sent: &mpsc::Receiver<T>, quiet: Duration, longest: Duration) -> Option<Vec<T>> {
    let mut all = vec![sent.recv().ok()?];
    let end = Instant::now() + longest;
    while Instant::now() < end
        && let Ok(one) = sent.recv_timeout(quiet)
    {
        all.push(one);
    }
    Some(all)
}

/// Whether the card has [`ROOM`], within ten seconds: a change of the render
/// size in the world leaves none until what it replaces is freed.
fn room_soon() -> bool {
    const LOOKS: u32 = 40;
    (0..LOOKS).any(|look| {
        if look != 0 {
            std::thread::sleep(QUIET);
        }
        room(crate::cardmem::sweep_figures())
    })
}

/// Unknown figures: it has not.
fn room(figures: Option<Figures>) -> bool {
    figures.is_some_and(|f| f.budget.saturating_sub(f.used) >= ROOM)
}

/// A list that is never sent, and a place for a view.
struct Scratch {
    device: ID3D12Device,
    list: ID3D12GraphicsCommandList,
    allocator: ID3D12CommandAllocator,
    view: ID3D12DescriptorHeap,
}

impl Scratch {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let one = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: 1, ..Default::default() };
        // SAFETY: plain object creation; the list is closed before anything
        // else is done with it.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None)?;
            list.Close()?;
            Ok(Self { device: device.clone(), list, allocator, view: device.CreateDescriptorHeap(&one)? })
        }
    }

    /// Records a clear of all of `texture`, and forgets it.
    fn clear(&self, texture: &ID3D12Resource, depth: f32, stencil: u8) -> windows::core::Result<()> {
        let _zone = larp_tracy::zone!("depth memory: a clear nobody sends");
        // SAFETY: a live texture, its views written over one another in a slot
        // of our own (a list reads such a view as it records), and a list only
        // this thread has, never sent and closed before its allocator is reset.
        unsafe {
            let slot = self.view.GetCPUDescriptorHandleForHeapStart();
            self.list.Reset(&self.allocator, None)?;
            for (view, planes) in views(&texture.GetDesc()) {
                self.device.CreateDepthStencilView(texture, Some(&view), slot);
                self.list.ClearDepthStencilView(slot, planes, depth, stencil, None);
            }
            self.list.Close()?;
            self.allocator.Reset()
        }
    }
}

/// A depth view of each level of a texture, with all its layers, and what
/// there is to clear in it; none for one of several samples.
fn views(desc: &D3D12_RESOURCE_DESC) -> Vec<(D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_CLEAR_FLAGS)> {
    const WITH_STENCIL: [u32; 2] = [20, 45];
    let own = desc.Format.0 as u32;
    // The texture is typeless where shaders read it too.
    let format = crate::resource::DEPTH_FORMATS.iter().find(|&&(typed, typeless)| own == typed || own == typeless);
    let Some(&(format, _)) = format else { return Vec::new() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count > 1 {
        return Vec::new();
    }
    let planes =
        if WITH_STENCIL.contains(&format) { D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL } else { D3D12_CLEAR_FLAG_DEPTH };
    let layers = u32::from(desc.DepthOrArraySize);
    let view = |level| {
        let (dimension, which) = if layers > 1 {
            let all = D3D12_TEX2D_ARRAY_DSV { MipSlice: level, FirstArraySlice: 0, ArraySize: layers };
            (D3D12_DSV_DIMENSION_TEXTURE2DARRAY, D3D12_DEPTH_STENCIL_VIEW_DESC_0 { Texture2DArray: all })
        } else {
            (D3D12_DSV_DIMENSION_TEXTURE2D, D3D12_DEPTH_STENCIL_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_DSV { MipSlice: level } })
        };
        let desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT(format as i32),
            ViewDimension: dimension,
            Flags: D3D12_DSV_FLAG_NONE,
            Anonymous: which,
        };
        (desc, planes)
    };
    (0..u32::from(desc.MipLevels)).map(view).collect()
}

#[cfg(test)]
mod tests;
