//! The thread that writes the frame lines.

use super::*;

pub(super) struct Reporter {
    pub(super) state: Mutex<ReporterState>,
    pub(super) wake: std::sync::Condvar,
    pub(super) aborted: AtomicBool,
    pub(super) lost: AtomicU64,
}

pub(super) static METER_REPORTS: Reporter = Reporter::new();

pub(super) const METER_REPORT_THREAD: &str = "larp-meter-report";
pub(super) const METER_REPORT_ROOM: usize = 4;
pub(super) const METER_REPORT_FLUSH: std::time::Duration = std::time::Duration::from_millis(250);
pub(super) const METER_REPORT_POLL: std::time::Duration = std::time::Duration::from_millis(2);

impl Reporter {
    pub(super) const fn new() -> Self {
        Reporter {
            state: Mutex::new(ReporterState::new()),
            wake: std::sync::Condvar::new(),
            aborted: AtomicBool::new(false),
            lost: AtomicU64::new(0),
        }
    }

    pub(super) fn lock(&self) -> std::sync::MutexGuard<'_, ReporterState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn send(&'static self, job: ReportJob) {
        let mut state = match self.state.try_lock() {
            Ok(s) => s,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                self.lost.fetch_add(1, Ordering::Relaxed);
                return;
            }
        };
        if state.draining || state.spawn_failed || state.queue.len() >= METER_REPORT_ROOM {
            self.lost.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if state.worker.is_none() {
            match std::thread::Builder::new()
                .name(METER_REPORT_THREAD.into())
                .spawn(move || self.work())
            {
                Ok(h) => state.worker = Some(h),
                Err(_) => {
                    state.spawn_failed = true;
                    self.lost.fetch_add(1, Ordering::Relaxed);
                    return;
                }
            }
        }
        state.queue.push_back(job);
        self.wake.notify_one();
    }

    pub(super) fn work(&self) {
        let _thread = ReportThread::enter();
        while let Some(job) = self.next() {
            job(self.lost.swap(0, Ordering::Relaxed), &self.aborted);
            let mut state = self.lock();
            state.active = false;
            self.wake.notify_all();
        }
    }

    pub(super) fn next(&self) -> Option<ReportJob> {
        let mut state = self.lock();
        loop {
            if self.aborted.load(Ordering::SeqCst) {
                return None;
            }
            if let Some(job) = state.queue.pop_front() {
                state.active = true;
                return Some(job);
            }
            if state.draining {
                return None;
            }
            state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub(super) fn finish(&self, within: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + within;
        let handle = {
            let mut state = self.lock();
            state.draining = true;
            self.wake.notify_all();
            loop {
                if state.queue.is_empty() && !state.active {
                    break state.worker.take();
                }
                let left = deadline.saturating_duration_since(std::time::Instant::now());
                if left.is_zero() {
                    self.aborted.store(true, Ordering::SeqCst);
                    self.wake.notify_all();
                    return false;
                }
                state = self
                    .wake
                    .wait_timeout(state, METER_REPORT_POLL.min(left))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
        };
        if let Some(h) = handle {
            let _ = h.join();
        }
        true
    }

    #[cfg(test)]
    pub(super) fn finish_then(&self, within: std::time::Duration, summary: impl FnOnce()) {
        if self.finish(within) {
            summary();
        }
    }
}

pub(super) fn lost_reports_line(lost: u64) {
    if lost > 0 {
        tracing::warn!(
            "frame meter: {lost} reports dropped since the last one written (the report thread was behind)"
        );
    }
}

pub(super) struct ReportThread {
    pub(super) uninit: Option<unsafe extern "system" fn()>,
}

impl ReportThread {
    pub(super) fn enter() -> Self {
        use windows_sys::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
        };
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        type CoInit = unsafe extern "system" fn(*const std::ffi::c_void, u32) -> i32;
        type CoUninit = unsafe extern "system" fn();
        const COINIT_MULTITHREADED: u32 = 0;
        // SAFETY: priority hint on our dedicated report thread.
        let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
        // SAFETY: ole32 loaded from System32; NUL-terminated export names.
        let uninit = unsafe {
            let dll: Vec<u16> = "ole32.dll".encode_utf16().chain([0]).collect();
            let module = LoadLibraryExW(dll.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
            if module.is_null() {
                None
            } else {
                let init = GetProcAddress(module, c"CoInitializeEx".as_ptr().cast())
                    .map(|f| std::mem::transmute::<unsafe extern "system" fn() -> isize, CoInit>(f));
                let uninit = GetProcAddress(module, c"CoUninitialize".as_ptr().cast())
                    .map(|f| std::mem::transmute::<unsafe extern "system" fn() -> isize, CoUninit>(f));
                match (init, uninit) {
                    (Some(init), Some(uninit)) if init(std::ptr::null(), COINIT_MULTITHREADED) >= 0 => {
                        Some(uninit)
                    }
                    _ => None,
                }
            }
        };
        ReportThread { uninit }
    }
}

impl Drop for ReportThread {
    fn drop(&mut self) {
        if let Some(uninit) = self.uninit {
            // SAFETY: paired with successful `CoInitializeEx` on this same thread.
            unsafe { uninit() };
        }
    }
}

pub(super) struct MeterReport {
    pub(super) intervals: Vec<u32>,
    pub(super) submit_ahead_frames: u64,
    pub(super) frames: f64,
    pub(super) fps: f64,
    pub(super) ms: f64,
    pub(super) cpu: f64,
    pub(super) copy_ms: f64,
    pub(super) copy_mb: f64,
    pub(super) gpu: f64,
    pub(super) back_ms: f64,
    pub(super) back_mb: f64,
    pub(super) draws: f64,
    pub(super) dropped: f64,
    pub(super) indirect: f64,
    pub(super) picked: f64,
    pub(super) picked_ms: f64,
    pub(super) picked_views: f64,
    pub(super) picked_copies: f64,
    pub(super) twin_to_depth: f64,
    pub(super) twin_to_colour: f64,
    pub(super) planes: f64,
    pub(super) card: [u64; 10],
    pub(super) small_taken: [f64; 2],
    pub(super) merge_settles: [f64; 4],
    pub(super) heap_pass_why: [f64; 5],
    pub(super) freed_slots: [f64; 2],
    #[cfg(feature = "diagnostics")]
    pub(super) copy_stats_frames: f64,
    #[cfg(feature = "diagnostics")]
    pub(super) slow: [u64; 3],
    #[cfg(feature = "diagnostics")]
    pub(super) drops: Vec<(String, u64)>,
}

impl MeterReport {
    #[inline(never)]
    pub(super) fn emit(self, lost: u64, aborted: &AtomicBool) {
        if aborted.load(Ordering::SeqCst) {
            return;
        }
        lost_reports_line(lost);
        let frames = self.frames;
        Meter::intervals_line(self.intervals);
        crate::submitahead::line(self.submit_ahead_frames as f64);
        crate::reflex::line();
        crate::tickhold::line();
        crate::shown::line();
        crate::kernelcalls::line();
        #[cfg(feature = "diagnostics")]
        crate::descriptor::makings_line();
        #[cfg(feature = "diagnostics")]
        tracing::debug!(
            "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
            self.slow[0] as f64 / frames,
            self.slow[1] as f64 / 1e3 / frames,
            self.slow[2] as f64 / 1e3
        );
        {
            use crate::shadow::SMALL;
            let taken = self.small_taken;
            let merge = self.merge_settles;
            tracing::debug!(
                "small title buffers' copies (under the least size of a copy in the card's memory) alive: {} in the \
                 PC's memory; per frame: {:.0} asked for in the card's memory, {:.0} in the PC's memory only; \
                 settles asked by the merge of title bytes under flights' writes, per frame, by why: not \
                 write-watched {:.2}, the journal could not say {:.2}, no snapshot {:.2}, too many changed runs for \
                 copies in the card's memory {:.2}",
                SMALL[0].load(Ordering::Relaxed),
                taken[0],
                taken[1],
                merge[0],
                merge[1],
                merge[2],
                merge[3],
            );
        }
        {
            let per_frame = |i: usize| self.card[i] as f64 / frames;
            tracing::debug!(
                "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                 {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                 ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                self.card[7],
                self.card[8] >> 20,
                self.card[9] >> 20,
                per_frame(0) / 1e6,
                per_frame(1),
                per_frame(2),
                per_frame(3),
                per_frame(4) / 1e6,
                per_frame(5),
                per_frame(6) / 1e3
            );
        }
        crate::made::log(frames);
        crate::allocators::log(frames);
        {
            let why = self.heap_pass_why;
            let freed = self.freed_slots;
            // The sweep is a diagnostics build's (`crate::draw`'s pass).
            #[cfg(feature = "diagnostics")]
            let sweep = {
                let found = [0, 1, 2, 3, 4]
                    .map(|i| crate::draw::HEAP_SWEEP_FOUND[i].load(Ordering::Relaxed));
                format!(
                    "{:.0} as the sweep's share; slots the sweep found changed that none of those had named, so far: {} \
                     whose view had ended, {} whose memory has no copy any more, {} with a copy where there was none, {} \
                     with another copy, {} reading another range of the same copy",
                    why[4], found[0], found[1], found[2], found[3], found[4],
                )
            };
            #[cfg(not(feature = "diagnostics"))]
            let sweep = "no sweep in this build";
            tracing::debug!(
                "buffer views picked by index, looked at per frame by what named them: {:.0} written, {:.0} whose \
                 view a release ended, {:.0} whose memory's host copies changed, {:.0} in a pass over all of them, \
                 {sweep}; view slots the title freed per frame: {:.0}, {:.0} of them holding a buffer view (named as \
                 written)",
                why[0],
                why[1],
                why[2],
                why[3],
                freed[0],
                freed[1],
            );
        }
        tracing::debug!(
            "heap buffer views picked by index per frame: {:.1} passes, {:.1} ms, {:.0} \
             buffer views looked at, {:.0} host copies refreshed; texture slots written so far: {placed} \
             placed, {objects} of objects; buffer views left null as the host would refuse them, so far: {refused}",
            self.picked,
            self.picked_ms,
            self.picked_views,
            self.picked_copies,
            placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
            objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed),
            refused = crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
        );
        tracing::debug!(
            "depth textures with unordered access, so far: {du0} made, bound as depth {du1} times, cleared as depth \
             {du2} times, unordered views refused {du3} times; depth twins: {} alive, {} depth textures left without \
             one; per frame: twin copies {:.1} into depth textures and {:.1} into twins, \
             depth planes drawn from their twins {:.1}; depth planes not given back to a twin, so far: {}; \
             pairs with a plane pass proved behind the pass (LARP_TWIN_OPT), so far: {}, their copies left out: {}; \
             plane passes ended in the depth-write layout (LARP_TWIN_FAST), so far: {}; pairs with a plane pass \
             proved behind the copy into their twins (LARP_TWIN_SKIP_CLEAN), so far: {}; twin copies left out as \
             no unordered view of the twin was made (LARP_TWIN_ASKED_GATE), so far: {} in, {} out; plane passes \
             drawn from the title's view heap (LARP_PLANE_MAIN_HEAP), so far: {}, from their own: {};                  barrier calls left out by batching twin transitions (LARP_TWIN_BATCH_BARRIERS), so far: {}; title                  barrier calls naming a twin queued with the pending batch (LARP_TWIN_COALESCE), so far: {}",
            crate::resource::TWINS[0].load(Ordering::Relaxed),
            crate::resource::TWINS[1].load(Ordering::Relaxed),
            self.twin_to_depth,
            self.twin_to_colour,
            self.planes,
            crate::resource::PLANES[1].load(Ordering::Relaxed),
            TWIN_OPT_PROVED[0].load(Ordering::Relaxed),
            TWIN_OPT_PROVED[1].load(Ordering::Relaxed),
            TWIN_FAST_FOLDED.load(Ordering::Relaxed),
            TWIN_SKIP_CLEAN_PROVED.load(Ordering::Relaxed),
            TWIN_GATED[0].load(Ordering::Relaxed),
            TWIN_GATED[1].load(Ordering::Relaxed),
            PLANE_PASS_HEAPS[0].load(Ordering::Relaxed),
            PLANE_PASS_HEAPS[1].load(Ordering::Relaxed),
            TWIN_BATCHED.load(Ordering::Relaxed),
            crate::barriers::TWIN_CALLS_QUEUED.load(Ordering::Relaxed),
            du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
            du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
            du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
            du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
        );
        let late: [u64; 3] = std::array::from_fn(|i| TWINS_LATE[i].load(Ordering::Relaxed));
        if late[0] != 0 {
            tracing::info!(
                "copies of depth textures into their twins left due at the title's barrier (LARP_TWIN_GIVE_LATE), \
                 so far: {}, of them {} written over whole by a dispatch and {} never needed, the copy back left \
                 out too",
                late[0],
                late[1],
                late[2],
            );
        }
        let reused = crate::indirect::SPLITS_REUSED.load(Ordering::Relaxed);
        if reused != 0 {
            tracing::info!("split dispatch records run again from their last clamp (LARP_CLAMP_REUSE), so far: {reused}");
        }
        tracing::debug!(
            "list upload buffers (LARP_UPLOAD_POOL), so far: {} taken from the pool, {} made for it, {} given \
             back, {} let go; {:.1} MB in the pool",
            UPLOAD_POOL.stats[0].load(Ordering::Relaxed),
            UPLOAD_POOL.stats[1].load(Ordering::Relaxed),
            UPLOAD_POOL.stats[2].load(Ordering::Relaxed),
            UPLOAD_POOL.stats[3].load(Ordering::Relaxed),
            UPLOAD_POOL.bytes.load(Ordering::Relaxed) as f64 / 1e6,
        );
        tracing::info!(
            "{:.1} fps, {:.1} ms/frame ({:.1} ms preparing: copies {:.1} ms {:.1} MB; {:.1} ms \
             on the GPU; {:.1} ms copying back {:.1} MB), {:.0} draws/frame; dropped per frame: \
             {:.0} without a host pipeline ({making} being made), {:.0} indirect executions",
            self.fps,
            self.ms,
            self.cpu,
            self.copy_ms,
            self.copy_mb,
            self.gpu,
            self.back_ms,
            self.back_mb,
            self.draws,
            self.dropped,
            self.indirect,
            making = crate::pipeline::making(),
        );
        tracing::debug!(
            "so far: title barrier calls joined to a pending batch whose globals cover theirs {}, legacy UAV                  barriers left out or joined to the enhanced batch {} (LARP_LIST_START_DEDUP); clears of whole                  render target views {} and depth views {} for covering rectangles (LARP_S3_FAST_CLEAR); texture-then-global                  barrier calls joined {} (LARP_COALESCE_MIXED_BARRIERS); empty state-only thin lists never translated {};                  discarded alias-pool textures zeroed {} (LARP_DISCARD_ZERO)",
            crate::barriers::LIST_START_DEDUPED[0].load(Ordering::Relaxed),
            crate::barriers::LIST_START_DEDUPED[1].load(Ordering::Relaxed),
            crate::barriers::S3_FAST_CLEARS[0].load(Ordering::Relaxed),
            crate::barriers::S3_FAST_CLEARS[1].load(Ordering::Relaxed),
            crate::barriers::MIXED_COALESCED.load(Ordering::Relaxed),
            crate::list::empty_lists_elided(),
            crate::barriers::DISCARD_ZEROED.load(Ordering::Relaxed),
        );
        if aborted.load(Ordering::SeqCst) {
            return;
        }
        crate::cardzones::report();
        #[cfg(not(feature = "diagnostics"))]
        crate::rt::completeness(self.submit_ahead_frames as f64);
        crate::queue::forced_report(frames);
        crate::mip_bias::report();
        if let Some(report) = ON_EVERY_REPORT.get() {
            report();
        }
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::log(self.copy_stats_frames);
            let reports = ON_REPORT.lock().unwrap_or_else(|e| e.into_inner()).clone();
            for report in reports {
                report();
            }
            for (why, n) in self.drops.iter().take(40) {
                tracing::debug!(
                    "draws dropped without a host pipeline: {:.1} a frame, {why}",
                    *n as f64 / frames
                );
            }
        }
    }
}

#[cfg(test)]
pub(super) mod pace_presents_tests {
    use super::{BUFFERS, MIN_BUFFERS, excess_flight, paced_in_flight_with, plain_buffers};
    use std::collections::VecDeque;

    #[test]
    fn plain_buffers_stay_between_two_and_four() {
        assert_eq!(plain_buffers(None), BUFFERS);
        assert_eq!(plain_buffers(Some("bad")), BUFFERS);
        assert_eq!(plain_buffers(Some("0")), MIN_BUFFERS);
        assert_eq!(plain_buffers(Some("2")), MIN_BUFFERS);
        assert_eq!(plain_buffers(Some(" 3 ")), 3);
        assert_eq!(plain_buffers(Some("9")), 4);
    }

    #[test]
    fn a_present_waits_only_for_flights_past_the_cap() {
        let mut flights = VecDeque::from([5, 7]);
        assert_eq!(excess_flight(&mut flights, 4, 1), Some(5));
        assert_eq!(flights, [7]);
        assert_eq!(excess_flight(&mut flights, 7, 1), None);
        assert!(flights.is_empty());
        let mut two = VecDeque::from([10, 11]);
        assert_eq!(excess_flight(&mut two, 9, 2), Some(10));
        assert_eq!(excess_flight(&mut two, 9, 2), None);
        let mut none = VecDeque::from([1, 2, 3]);
        assert_eq!(excess_flight(&mut none, 0, 0), None);
        assert_eq!(none.len(), 3);
    }

    #[test]
    fn streamline_and_reflex_skip_host_pacing_and_default_caps_to_one() {
        let mut asked = false;
        assert_eq!(
            paced_in_flight_with(true, true, 0, || {
                asked = true;
                3
            }),
            None
        );
        assert!(!asked, "Streamline must skip host pacing without querying buffers");
        assert_eq!(paced_in_flight_with(false, false, 0, || 3), None);
        assert_eq!(paced_in_flight_with(false, true, 42, || 3), None);
        assert_eq!(
            paced_in_flight_with(false, true, 0, || {
                asked = true;
                3
            }),
            Some(1)
        );
        assert!(asked);
        assert_eq!(paced_in_flight_with(false, true, 0, || 2), None);
        assert_eq!(paced_in_flight_with(false, true, 0, || 4), Some(2));
    }
}
