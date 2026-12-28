// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
// Performance changes adapted from VODKA v0.7.7 (2b49376), GPL-3.0-or-later.
//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Supported convolutions run on dedicated workers by default.
//!
//! Mono convolutions of 1024-frame blocks are computed on the CPU ([`conv`]):
//! the only streams the title activates (one wet-only convolution on each
//! channel of its two reverb submixes; four 256-frame mixer blocks make one
//! command, gains 1 and 1). The impulse response is
//! the title's wave asset as stored, in the coprocessor's own layout:
//! 2048-float partitions of interleaved complex bins (a last partition
//! starting with the word 0xFFFFACE1 is a marker, not response), convolved
//! with a ring of the input blocks' spectra. The title's code computes no
//! transform, so the layout is read off the assets, not off the code.
// shortcut: stereo and 512-frame convolutions, and the other block
// transforms, are not computed (the title activates none); their outputs
// are zeros.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

use super::apu::workers::{Pool, Workers};
use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    status: Box<UnsafeCell<Status>>,
    id: u32,
    asynchronous: bool,
    blocks: Blocks,
    /// A mono convolution of 1024-frame blocks, computed here ([`conv`]);
    /// `None` for every other stream, whose output is silence.
    conv: Mutex<Option<conv::Convolver>>,
}

const MAX_IN_FLIGHT: u32 = 2;
static LATE: AtomicU64 = AtomicU64::new(0);
static FULL: AtomicU64 = AtomicU64::new(0);

/// The mixer must let the worker run when both slots are occupied. Share
/// the buffer pool's lock so checking capacity and parking cannot miss a
/// completion. The worker never holds this lock while convolving.
#[derive(Default)]
struct Blocks {
    state: Mutex<BlockState>,
    completed: Condvar,
}

#[derive(Default)]
struct BlockState {
    in_flight: u32,
    waiters: u32,
    spare: Vec<Vec<f32>>,
}

impl Blocks {
    fn new(asynchronous: bool) -> Self {
        let mut blocks = Self::default();
        if asynchronous {
            // A late block may overlap the next one. Keep both buffers
            // across bursts instead of allocating a second one every time.
            blocks.state.get_mut().unwrap().spare = (0..MAX_IN_FLIGHT)
                .map(|_| Vec::with_capacity(conv::BLOCK))
                .collect();
        }
        blocks
    }

    // The second result permits inline completion only when this command
    // has no predecessor in flight. The title has one submitter per stream.
    fn reserve(&self, copy: bool, ticket: u32) -> (Option<Vec<f32>>, bool) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let full = state.in_flight >= MAX_IN_FLIGHT;
        if full {
            state.waiters += 1;
            state = self
                .completed
                .wait_while(state, |s| s.in_flight >= MAX_IN_FLIGHT)
                .unwrap_or_else(|e| e.into_inner());
            state.waiters -= 1;
        }
        let late = state.in_flight != 0;
        state.in_flight += 1;
        let input = copy.then(|| state.spare.pop().unwrap_or_default());
        drop(state);
        if full && FULL.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(
                "audio DSP: a block waited for room, {MAX_IN_FLIGHT} of its stream's blocks still in flight (said once)"
            );
        }
        if late && LATE.fetch_add(1, Ordering::Relaxed) < 5 {
            tracing::debug!(
                ticket,
                "audio DSP: block reserved while previous block still running"
            );
        }
        (input, !late)
    }

    /// Last access to the stream. Notify under the lock so teardown cannot
    /// free the condition variable before this worker has finished using it.
    fn complete(&self, input: Option<Vec<f32>>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(input) = input {
            state.spare.push(input);
        }
        state.in_flight -= 1;
        if state.waiters != 0 {
            self.completed.notify_all();
        }
    }

    fn drain(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.in_flight == 0 {
            return;
        }
        state.waiters += 1;
        let (mut state, timeout) = self
            .completed
            .wait_timeout_while(state, Duration::from_secs(5), |s| s.in_flight != 0)
            .unwrap_or_else(|e| e.into_inner());
        if timeout.timed_out() {
            let left = state.in_flight;
            drop(state);
            tracing::error!(
                left,
                "audio DSP: deactivate still waiting after 5 s for worker threads to drain"
            );
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state = self
                .completed
                .wait_while(guard, |s| s.in_flight != 0)
                .unwrap_or_else(|e| e.into_inner());
        }
        state.waiters -= 1;
    }
}

fn asynchronous() -> bool {
    super::apu::asynchronous()
}


struct Job {
    stream: *const Stream,
    input: Option<Vec<f32>>,
    title_input: *const f32,
    gains: [f32; 2],
    output: *mut f32,
    ticket: u32,
}

// SAFETY: stream outlives its blocks (deactivation drains `in_flight`), and
// `output` is the title's buffer for this block.
unsafe impl Send for Job {}

fn workers() -> &'static Workers<Job> {
    static WORKERS: OnceLock<Workers<Job>> = OnceLock::new();
    WORKERS.get_or_init(|| Workers::new(Pool::Dsp, run))
}

/// CPU convolution of mono 1024-frame blocks with a partitioned
/// frequency-domain impulse response.
pub mod conv;

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::debug!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP: connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected once.
    let active = *unsafe { &*dsp }.active.lock().unwrap_or_else(|e| e.into_inner());
    if active != 0 {
        tracing::warn!(active, "audio DSP: disconnected with streams still active; keeping connection alive for them");
        return S_OK;
    }
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    tracing::trace!(
        kind,
        options,
        frames,
        channels,
        "audio DSP stream: activated"
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let conv = if kind == CONVOLUTION && channels == 1 && frames == conv::BLOCK as u32 {
        let (ir, ir_floats) = (desc.ir, desc.ir_floats);
        // SAFETY: the title's impulse response, `ir_floats` floats, read
        // (copied) here at activation as the hardware takes it.
        let ir = (!ir.is_null() && ir_floats != 0)
            .then(|| unsafe { std::slice::from_raw_parts(ir, ir_floats as usize) });
        ir.and_then(conv::Convolver::new)
    } else {
        None
    };
    static IDS: AtomicU32 = AtomicU32::new(0);
    let async_mode = conv.is_some() && asynchronous();
    let new = Box::new(Stream {
        dsp,
        frames: desc.frames,
        channels: desc.channels,
        status: Box::new(UnsafeCell::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        })),
        id: IDS.fetch_add(1, Ordering::Relaxed),
        asynchronous: async_mode,
        blocks: Blocks::new(async_mode),
        conv: Mutex::new(conv),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(new.status.get().cast_const());
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // Wait for any in-flight worker block before freeing the stream.
    // SAFETY: made by `XDspActivate`, not yet deactivated.
    unsafe { &(*stream).blocks }.drain();
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Submits one block: mono 1024-frame convolution runs asynchronously on
/// high-priority DSP workers (`LARP_AUDIO_ASYNC`, default on) off the title's
/// mixer thread; other modes write silence and complete at once.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (s, command) = unsafe { (&*stream, &*command) };
    let status = s.status.get();
    // SAFETY: only the submitting thread writes `submitted`.
    let next = unsafe { std::ptr::read_volatile(&raw const (*status).submitted) }.wrapping_add(1);
    let mut silent = false;
    let input = if s.asynchronous {
        let copy = !command.output.is_null() && !command.input.is_null();
        let (input, first) = s.blocks.reserve(copy, next);
        input.map(|mut block| {
            // SAFETY: mono 1024-frame convolution input block.
            let raw = unsafe { std::slice::from_raw_parts(command.input, conv::BLOCK) };
            // No predecessor and no live history: avoid the worker queue,
            // input copy and FFT. Never block the mixer on a running FFT.
            silent = first && s.conv.try_lock().is_ok_and(|mut c| {
                c.as_mut().is_none_or(|c| c.skip_silence(raw))
            });
            if !silent {
                block.clear();
                block.extend_from_slice(raw);
            }
            block
        })
    } else {
        None
    };
    let job = Job {
        stream: s,
        input,
        title_input: command.input,
        gains: command.gains,
        output: command.output,
        ticket: next,
    };
    // SAFETY: the status block is read by title code on other threads.
    unsafe { std::ptr::write_volatile(&raw mut (*status).submitted, next) };
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    if silent {
        // SAFETY: both buffers were present and the input borrow has ended,
        // including when the title submitted an in-place convolution.
        unsafe { std::ptr::write_bytes(job.output, 0, conv::BLOCK) };
        finish(s, job.input, next, S_OK);
    } else if s.asynchronous {
        if let Err(job) = workers().send(s.id as usize, job) {
            run(job);
        }
    } else {
        run(job);
    }
    S_OK
}

fn run(job: Job) {
    let Job { stream, input, title_input, gains, output, ticket } = job;
    // SAFETY: stream outlives its blocks (deactivation drains `in_flight`).
    let s = unsafe { &*stream };
    let mut result = S_OK;
    if !output.is_null() {
        let mut conv = s.conv.lock().unwrap_or_else(|e| e.into_inner());
        let inline;
        let given: Option<&[f32; conv::BLOCK]> = match input.as_deref() {
            Some(copied) => copied.try_into().ok(),
            None if !title_input.is_null() && conv.is_some() => {
                // The title can convolve in place. Finish reading its input
                // before borrowing any of the same samples for output.
                // SAFETY: synchronous submission keeps the full input block live.
                inline = unsafe { title_input.cast::<[f32; conv::BLOCK]>().read_unaligned() };
                Some(&inline)
            }
            None => None,
        };
        match (conv.as_mut(), given) {
            (Some(c), Some(in_arr)) => {
                // SAFETY: output holds one block and input is a private copy.
                let out_slice = unsafe { std::slice::from_raw_parts_mut(output, conv::BLOCK) };
                let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    c.process(in_arr, gains, out_slice);
                }));
                if ran.is_err() {
                    tracing::error!("audio DSP: convolution panicked; outputting silence and disabling stream reverb");
                    out_slice.fill(0.0);
                    *conv = None;
                    result = E_FAIL;
                }
            }
            _ => {
                let samples = (s.frames * s.channels) as usize;
                // SAFETY: title's output buffer holds one block of the stream.
                unsafe { std::ptr::write_bytes(output, 0, samples) };
            }
        }
    }
    finish(s, input, ticket, result);
}

fn finish(s: &Stream, input: Option<Vec<f32>>, ticket: u32, result: HRESULT) {
    let status = s.status.get();
    // SAFETY: release fence ensures output samples are visible before `completed`.
    unsafe {
        std::ptr::write_volatile(&raw mut (*status).result, result);
        fence(Ordering::Release);
        std::ptr::write_volatile(&raw mut (*status).completed, ticket);
    }
    if s.asynchronous {
        s.blocks.complete(input);
    }
}

#[cfg(test)]
#[test]
fn idle_async_dsp_completes_in_place_without_copying_or_queuing() {
    let mut ir = [0.0; 4 * conv::BLOCK];
    ir[2 * conv::BLOCK] = 1.0;
    let mut stream = Stream {
        dsp: std::ptr::null_mut(),
        frames: conv::BLOCK as u32,
        channels: 1,
        status: Box::new(UnsafeCell::new(Status {
            submitted: 0, completed: 0, reserved: 0, result: E_FAIL,
        })),
        id: 0,
        asynchronous: true,
        blocks: Blocks::new(true),
        conv: Mutex::new(conv::Convolver::new(&ir)),
    };
    let mut samples = [-0.0; conv::BLOCK];
    let mut ticket = 0;
    for i in 1..=4 {
        samples[0] = f32::NAN;
        let buffer = samples.as_mut_ptr();
        let command = Command {
            gains: [1.0; 2], input: buffer, output: buffer, reserved: 0,
        };
        assert_eq!(XDspSubmitCommand(&mut stream, &command, &mut ticket), S_OK);
        stream.blocks.drain();
        let status = stream.status.get_mut();
        assert_eq!((ticket, status.submitted, status.completed, status.result), (i, i, i, S_OK));
        assert!(samples.iter().all(|v| v.to_bits() == 0));
        let state = stream.blocks.state.lock().unwrap();
        assert_eq!(state.spare.len(), MAX_IN_FLIGHT as usize);
        assert!(state.spare.iter().all(Vec::is_empty));
    }
}

#[cfg(test)]
#[test]
fn overlapping_dsp_submissions_reuse_both_preallocated_buffers() {
    let blocks = Blocks::new(true);
    let mut original = [0; 2];
    for i in 0..8 {
        let (a, first) = blocks.reserve(true, i * 2);
        let (b, next) = blocks.reserve(true, i * 2 + 1);
        assert!(first && !next);
        let (a, b) = (a.unwrap(), b.unwrap());
        assert!(a.capacity() >= conv::BLOCK && b.capacity() >= conv::BLOCK);
        let mut ptrs = [a.as_ptr() as usize, b.as_ptr() as usize];
        ptrs.sort_unstable();
        assert_ne!(ptrs[0], ptrs[1]);
        if i == 0 {
            original = ptrs;
        }
        assert_eq!(ptrs, original);
        blocks.complete(Some(a));
        blocks.complete(Some(b));
    }
}

#[cfg(test)]
#[test]
fn full_stream_parks_until_one_completion_and_drains_after_the_last() {
    use std::sync::{Arc, mpsc};
    use std::time::Instant;

    const TIMEOUT: Duration = Duration::from_secs(2);
    let blocks = Arc::new(Blocks::default());
    let wait_for_park = |expected| {
        let start = Instant::now();
        loop {
            let state = blocks.state.lock().unwrap();
            assert_eq!(state.in_flight, expected);
            if state.waiters == 1 {
                break;
            }
            drop(state);
            assert!(start.elapsed() < TIMEOUT, "waiter did not park");
            std::thread::yield_now();
        }
    };

    let mut first = blocks.reserve(true, 1).0.unwrap();
    first.push(0.25);
    assert_eq!(blocks.reserve(false, 2), (None, false));
    let (sent, received) = mpsc::channel();
    let producer = Arc::clone(&blocks);
    let submit = std::thread::spawn(move || sent.send(producer.reserve(true, 3).0).unwrap());
    wait_for_park(2);
    blocks.complete(Some(first));
    let third = received.recv_timeout(TIMEOUT).unwrap().unwrap();
    submit.join().unwrap();
    assert_eq!(third, [0.25]);
    assert_eq!(blocks.state.lock().unwrap().in_flight, 2);

    // A command without a copy still releases its slot. Teardown must wait
    // for the remaining command before the owner can reclaim the stream.
    blocks.complete(None);
    let (sent, received) = mpsc::channel();
    let owner = Arc::clone(&blocks);
    let deactivate = std::thread::spawn(move || {
        owner.drain();
        sent.send(()).unwrap();
    });
    wait_for_park(1);
    blocks.complete(Some(third));
    received.recv_timeout(TIMEOUT).unwrap();
    deactivate.join().unwrap();
    let state = blocks.state.lock().unwrap();
    assert_eq!((state.in_flight, state.waiters), (0, 0));
}

#[cfg(test)]
#[test]
fn in_place_convolution_silences_only_invalid_samples_across_blocks() {
    let mut dsp = Dsp {
        max_streams: 1,
        active: Mutex::new(0),
    };
    let mut ir = vec![0.0; 4 * conv::BLOCK];
    ir[0] = 0.75;
    ir[2 * conv::BLOCK] = -0.25;
    let mut reference = conv::Convolver::new(&ir).unwrap();
    let desc = StreamDesc {
        kind: CONVOLUTION,
        options: 0,
        frames: conv::BLOCK as u32,
        channels: 1,
        ir_floats: ir.len() as u32,
        ir: ir.as_ptr(),
    };
    let mut status = std::ptr::null();
    let mut stream = std::ptr::null_mut();
    assert_eq!(
        XDspActivate(&mut dsp, &desc, &mut status, &mut stream),
        S_OK
    );
    // Tests submit synchronously. Check the damaged block, its reverb tail
    // and the first block after the two-partition ring has wrapped.
    for block in 0..3 {
        let mut samples = [0.0; conv::BLOCK];
        if block == 0 {
            samples[23] = 1.0;
        }
        let gains = [0.5, 1.0];
        let mut expected = [0.0; conv::BLOCK];
        reference.process(&samples, gains, &mut expected);
        if block == 0 {
            samples[0] = f32::NAN;
            samples[99] = f32::INFINITY;
            samples[conv::BLOCK - 1] = f32::NEG_INFINITY;
        }
        let buffer = samples.as_mut_ptr();
        let command = Command {
            gains,
            input: buffer,
            output: buffer,
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        assert_eq!(ticket, block + 1);
        assert_eq!(samples, expected);
        assert_eq!(samples.iter().any(|&x| x != 0.0), block < 2);
    }
    assert_eq!(XDspDeactivate(stream), S_OK);
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}
