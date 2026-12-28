//! The frame line: what each second of frames cost.

use super::*;

impl Plots {
    pub(super) fn new() -> Plots {
        Plots { at: None, last: Plots::read() }
    }

    pub(super) fn read() -> [u64; PLOTTED] {
        let mut v = [0; PLOTTED];
        if !larp_tracy::ON {
            return v;
        }
        v[0] = crate::draw::drawn();
        v[1] = crate::draw::dispatched();
        v[2] = crate::draw::dropped_now();
        v[3] = STARTED.load(Ordering::Relaxed);
        v[4] = SUBMISSION_US[0].load(Ordering::Relaxed);
        v[5] = SUBMISSION_US[1].load(Ordering::Relaxed);
        for i in 0..2 {
            v[6 + i] = PREPARING[i].load(Ordering::Relaxed);
        }
        v[8] = COPY_BACK[0].load(Ordering::Relaxed);
        v[9] = COPY_BACK[1].load(Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, count};
            for (i, c) in [C::Copies, C::CopyBytes, C::Refreshes, C::RefreshBytes, C::RecordCalls, C::RecordNs, C::WatchUs]
                .into_iter()
                .enumerate()
            {
                v[10 + i] = count(c);
            }
        }
        v
    }

    /// A frame was presented: its plots.
    pub(super) fn frame(&mut self) {
        if !larp_tracy::ON {
            return;
        }
        let now = Plots::read();
        let d: [f64; PLOTTED] = std::array::from_fn(|i| now[i].saturating_sub(self.last[i]) as f64);
        self.last = now;
        let at = std::time::Instant::now();
        if let Some(before) = self.at.replace(at) {
            larp_tracy::plot!("frame ms", (at - before).as_secs_f64() * 1e3);
        }
        larp_tracy::plot!("draws", d[0]);
        larp_tracy::plot!("dispatches", d[1]);
        larp_tracy::plot!("draws dropped", d[2]);
        larp_tracy::plot!("pipelines being made", crate::pipeline::making() as f64);
        larp_tracy::plot!("submissions", d[3]);
        larp_tracy::plot!("submissions: preparing ms", d[4] / 1e3);
        larp_tracy::plot!("submissions: waiting for the card ms", d[5] / 1e3);
        larp_tracy::plot!("copies ms", d[6] / 1e3);
        larp_tracy::plot!("copies MB", d[7] / 1e6);
        larp_tracy::plot!("copying back ms", d[8] / 1e3);
        larp_tracy::plot!("copying back MB", d[9] / 1e6);
        #[cfg(feature = "diagnostics")]
        {
            larp_tracy::plot!("title copies", d[10]);
            larp_tracy::plot!("title copies MB", d[11] / 1e6);
            larp_tracy::plot!("refreshes", d[12]);
            larp_tracy::plot!("refreshes MB", d[13] / 1e6);
            larp_tracy::plot!("list calls", d[14]);
            larp_tracy::plot!("list calls ms", d[15] / 1e6);
            larp_tracy::plot!("write-watch askings ms", d[16] / 1e3);
        }
    }

    /// The counters `which` were taken (set to 0) by a line.
    pub(super) fn taken(&mut self, which: &[usize]) {
        for &i in which {
            self.last[i] = 0;
        }
    }
}

/// A copy counter pair (microseconds and bytes). The once-a-second line
/// drains these counters *after* a present. Work between that sample and
/// the drain belongs to the next interval.
#[derive(Default)]
pub(super) struct HitchCopies {
    pub(super) last: [u64; 2],
    pub(super) carry: [u64; 2],
}

impl HitchCopies {
    pub(super) fn sample(&mut self, now: [u64; 2]) -> [u64; 2] {
        let last = std::mem::replace(&mut self.last, now);
        let carry = std::mem::take(&mut self.carry);
        // Treat an unexpected counter reset as zero activity.
        std::array::from_fn(|i| carry[i] + now[i].saturating_sub(last[i]))
    }

    pub(super) fn drained(&mut self, total: [u64; 2]) {
        self.carry = self.sample(total);
        self.last = [0; 2];
    }
}

#[test]
pub(super) fn hitch_copy_samples_separate_consecutive_frames() {
    let mut prep = HitchCopies::default();
    let mut back = HitchCopies::default();
    // The first present establishes the baseline, including any startup work.
    prep.sample([300, 500]);
    back.sample([50, 20]);
    assert_eq!(prep.sample([450, 900]), [150, 400]);
    assert_eq!(back.sample([50, 20]), [0, 0]);
    assert_eq!(prep.sample([450, 900]), [0, 0]);
    assert_eq!(back.sample([90, 70]), [40, 50]);
}

#[test]
pub(super) fn hitch_copy_samples_straddle_the_second_counter_reset() {
    let mut copies = HitchCopies::default();
    assert_eq!(copies.sample([400, 100]), [400, 100]);
    assert_eq!(copies.sample([550, 1000]), [150, 900]);
    copies.drained([600, 1020]);
    assert_eq!(copies.sample([250, 880]), [300, 900]);
    assert_eq!(copies.sample([250, 880]), [0, 0]);
    // A correction to elapsed time must not wrap or hide a byte delta.
    assert_eq!(copies.sample([200, 920]), [0, 40]);
    copies.drained([200, 920]);
    assert_eq!(copies.sample([5, 6]), [5, 6]);
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
pub(super) struct Meter {
    pub(super) since: std::time::Instant,
    pub(super) frames: u32,
    #[cfg(feature = "diagnostics")]
    pub(super) copy_stats_frames: u64,
    pub(super) drawn: u64,
    pub(super) logged: std::time::Instant,
    pub(super) submit_ahead_frames: u64,
    /// When the frame before was presented, and the times between
    /// presents since the last logged line, in microseconds
    /// ([`Meter::intervals_line`]).
    pub(super) presented: Option<std::time::Instant>,
    pub(super) intervals: Vec<u32>,
    pub(super) prep_copies: HitchCopies,
    pub(super) back_copies: HitchCopies,
    /// The caption the window had, once read.
    pub(super) caption: Option<Vec<u16>>,
    pub(super) plots: Plots,
}

/// `LARP_FRAME_TIMES=<file>`: every time between the title's presents, in microseconds, in the
/// order they happened, one line per report interval (`<unix ms> <us> <us> ...`). For benchmarks
/// that need the frame-by-frame distribution (true 1% lows) instead of the interval percentiles.
/// Off unless set; appends, so one file can hold a whole run.
pub(super) fn frame_times_out(times: &[u32]) {
    use std::io::Write;
    static OUT: OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> = OnceLock::new();
    let Some(out) = OUT.get_or_init(|| {
        let path = std::env::var_os("LARP_FRAME_TIMES")?;
        match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            Ok(file) => Some(Mutex::new(std::io::BufWriter::new(file))),
            Err(e) => {
                tracing::warn!(error = %e, "LARP_FRAME_TIMES: the file could not be opened; frame times are not written");
                None
            }
        }
    }) else {
        return;
    };
    if times.is_empty() {
        return;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let mut line = String::with_capacity(times.len() * 6 + 16);
    line.push_str(&now.to_string());
    for t in times {
        line.push(' ');
        line.push_str(&t.to_string());
    }
    line.push('\n');
    let mut out = out.lock().unwrap_or_else(|e| e.into_inner());
    if out.write_all(line.as_bytes()).and_then(|()| out.flush()).is_err() {
        static FAILED: std::sync::Once = std::sync::Once::new();
        FAILED.call_once(|| tracing::warn!("LARP_FRAME_TIMES: a write failed (said once)"));
    }
}

impl Meter {
    pub(super) fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            since: now,
            frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            drawn: crate::draw::drawn(),
            logged: now,
            submit_ahead_frames: 0,
            presented: None,
            intervals: Vec::new(),
            prep_copies: HitchCopies::default(),
            back_copies: HitchCopies::default(),
            caption: None,
            plots: Plots::new(),
        }
    }

    /// The line of the times between the title's presents since the last
    /// such line, each taken where the present call returned: how even
    /// the frames reach the screen, which the frame line's average does
    /// not say. The title moves its world by the time its frame before took,
    /// so what shows as uneven motion is the change from
    /// one time to the next.
    pub(super) fn intervals_line(mut times: Vec<u32>) {
        static REPORT_RT: OnceLock<bool> = OnceLock::new();
        if *REPORT_RT.get_or_init(|| crate::renderopt::enabled("LARP_FRAME_BENCH")) {
            let (redirected_builds, paired_copies) = crate::rt::build_activity();
            tracing::info!(redirected_builds, paired_copies, "cumulative ray tracing activity since startup");
        }
        frame_times_out(&times);
        if times.len() >= 2 {
            let mut steps: Vec<u32> = times.windows(2).map(|w| w[0].abs_diff(w[1])).collect();
            times.sort_unstable();
            steps.sort_unstable();
            let at = |sorted: &[u32], share: f64| {
                f64::from(sorted[((sorted.len() - 1) as f64 * share).round() as usize]) / 1e3
            };
            tracing::info!(
                "times between presents over {} frames: shortest {:.1} ms, median {:.1}, 95th percentile {:.1}, 99th \
                 {:.1}, longest {:.1}; change from one to the next: median {:.1} ms, 95th percentile {:.1}, largest {:.1}; \
                 total interval {} us",
                times.len(),
                at(&times, 0.0),
                at(&times, 0.5),
                at(&times, 0.95),
                at(&times, 0.99),
                at(&times, 1.0),
                at(&steps, 0.5),
                at(&steps, 0.95),
                at(&steps, 1.0),
                times.iter().map(|&us| u64::from(us)).sum::<u64>(),
            );
        }
    }

    /// Counts a presented frame.
    pub(super) fn frame(&mut self, hwnd: HWND) {
        let now = std::time::Instant::now();
        let h_us = HITCH_US.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
        #[cfg(feature = "diagnostics")]
        let fence_waits = crate::fence::waits::drain();
        let drawn_now = crate::draw::drawn();
        let frame_draws = drawn_now.saturating_sub(HITCH_DRAWN_PREV.swap(drawn_now, Ordering::Relaxed));
        let thresh = hitch_threshold_us();
        let [copies, back] = if thresh != 0 {
            [
                self.prep_copies.sample(PREPARING.each_ref().map(|v| v.load(Ordering::Relaxed))),
                self.back_copies.sample(COPY_BACK.each_ref().map(|v| v.load(Ordering::Relaxed))),
            ]
        } else {
            [[0; 2]; 2]
        };
        if let Some(before) = self.presented.replace(now) {
            let dt_us = (now - before).as_micros().min(u128::from(u32::MAX)) as u32;
            self.intervals.push(dt_us);
            crate::abtest::frame(dt_us, frame_draws, h_us[HITCH_PREP]);
            crate::cutlog::frame(dt_us, frame_draws, h_us[HITCH_PSO_WAIT]);
            crate::cardawake::frame(frame_draws);
            if thresh > 0 && u64::from(dt_us) >= thresh && !crate::pipeline::startup_active() {
                // Samples overlap across workers and nested waits. They
                // cannot be summed or subtracted from wall-clock time.
                tracing::warn!(
                    dt_ms = format_args!("{:.1}", f64::from(dt_us) / 1e3),
                    present_ms = format_args!("{:.1}", h_us[HITCH_PRESENT] as f64 / 1e3),
                    dlssfg_ms = format_args!("{:.1}", h_us[HITCH_DLSSFG] as f64 / 1e3),
                    prep_ms = format_args!("{:.1}", h_us[HITCH_PREP] as f64 / 1e3),
                    pre_prep_ms = format_args!("{:.1}", h_us[HITCH_PRE_PREP] as f64 / 1e3),
                    gpu_wait_ms = format_args!("{:.1}", h_us[HITCH_GPU_WAIT] as f64 / 1e3),
                    thin_wait_ms = format_args!("{:.1}", h_us[HITCH_THIN_WAIT] as f64 / 1e3),
                    reflex_ms = format_args!("{:.1}", h_us[HITCH_REFLEX] as f64 / 1e3),
                    frame_wait_ms = format_args!("{:.1}", h_us[HITCH_FRAME_WAIT] as f64 / 1e3),
                    heapfeed_ms = format_args!("{:.1}", h_us[HITCH_HEAPFEED] as f64 / 1e3),
                    pso_wait_ms = format_args!("{:.1}", h_us[HITCH_PSO_WAIT] as f64 / 1e3),
                    residency_ms = format_args!("{:.1}", h_us[HITCH_RESIDENCY] as f64 / 1e3),
                    heaps_ms = format_args!("{:.1}", h_us[HITCH_HEAPS] as f64 / 1e3),
                    copies_ms = format_args!("{:.1}", copies[0] as f64 / 1e3),
                    copies_mb = format_args!("{:.2}", copies[1] as f64 / 1e6),
                    copyback_ms = format_args!("{:.1}", back[0] as f64 / 1e3),
                    copyback_mb = format_args!("{:.2}", back[1] as f64 / 1e6),
                    draws = frame_draws,
                    making = crate::pipeline::making(),
                    "hitch: frame interval exceeded threshold"
                );
                #[cfg(feature = "diagnostics")]
                if let Some([(title_count, title_us), (null_count, null_us)]) = fence_waits {
                    tracing::warn!(
                        dt_us,
                        title_wait_on_address_count = title_count,
                        title_wait_on_address_us = title_us,
                        null_event_condvar_count = null_count,
                        null_event_condvar_us = null_us,
                        "fence waits: cumulative CPU elapsed for waits completed since last present across all threads \
                         (may overlap, neither GPU time nor frame attribution)"
                    );
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        tracing::trace!(target: "larp_gpu::frame", token = crate::frame::current(), "present: counted");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        self.frames += 1;
        self.submit_ahead_frames += 1;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        self.plots.frame();
        crate::list::thin_frame(now);
        crate::overlay::perf::frame();
        crate::cardzones::frame();
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        RECENT_DRAWS_PER_FRAME.store(draws as u64, std::sync::atomic::Ordering::Relaxed);
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] = [0, 1].map(|i| {
            SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
        });
        closing::line(frames);
        let prep = PREPARING.each_ref().map(|v| v.swap(0, Ordering::Relaxed));
        let back = COPY_BACK.each_ref().map(|v| v.swap(0, Ordering::Relaxed));
        if thresh != 0 {
            self.prep_copies.drained(prep);
            self.back_copies.drained(back);
        }
        let [copy_ms, copy_mb] = [0, 1].map(|i| prep[i] as f64 / [1e3, 1e6][i] / frames);
        let [back_ms, back_mb] = [0, 1].map(|i| back[i] as f64 / [1e3, 1e6][i] / frames);
        let dropped_count = crate::draw::take_dropped();
        let dropped = dropped_count as f64 / frames;
        self.plots.taken(&TAKEN_EACH_SECOND);
        let indirect_count = crate::list::take_indirect();
        let indirect = indirect_count as f64 / frames;
        // A single lost draw can round to zero in the per-frame summary.
        // Reuse the same interval and counters without draining them twice.
        #[cfg(feature = "replay")]
        if crate::capture::folder().is_some() {
            tracing::info!(
                target: "larp_gpu::visual",
                frames = frames as u32,
                pending = crate::pipeline::making(),
                dropped_count,
                indirect_count,
                "capture: render interval totals"
            );
        }
        let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
        let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
        let [spent, full] = [0, 1].map(|i| BUDGET_SPENT[i].swap(0, Ordering::Relaxed));
        tracing::debug!(
            "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame \
             by records clamped for their own draw (alone or replayed); the most of a list's indirect budget one run spent {:.2}%, \
             {full} runs spent all of it (their later records ran empty)",
            spent as f64 * 100.0 / f64::from(crate::indirect::budget()),
        );
        let (skipped, close_zeros) =
            (BUDGET_BEGINS_SKIPPED.swap(0, Ordering::Relaxed), BUDGET_CLOSE_ZEROS.swap(0, Ordering::Relaxed));
        if skipped != 0 || close_zeros != 0 {
            tracing::debug!(
                "indirect budgets a frame: {:.1} zeroed at close, {:.1} recordings began with no zeroing barrier (LARP_BUDGET_ZERO_AT_CLOSE)",
                close_zeros as f64 / frames,
                skipped as f64 / frames,
            );
        }
        let ([graphics_indirect, compute_indirect], shed) = crate::list::idle_indirect_report();
        if shed != 0 {
            tracing::debug!(
                shed,
                graphics_indirect,
                compute_indirect,
                "idle host lists' indirect scratch let go past LARP_IDLE_INDIRECT_CAP_MB (bytes)"
            );
        }
        let [batches, saved] = submit_batch::take_merged();
        let appended = APPENDED.swap(0, Ordering::Relaxed);
        let parked = AUTO_PARKED.swap(0, Ordering::Relaxed);
        if appended != 0 || parked != 0 {
            tracing::info!(
                "native lists per frame: {:.1} automatically parked, {:.1} maintenance sequences appended to title lists",
                parked as f64 / frames, appended as f64 / frames,
            );
        }
        if batches != 0 {
            tracing::debug!(
                "prelude helper lists a frame: {:.1} batches sent in one call, {:.1} ExecuteCommandLists saved (LARP_SUBMIT_PRELUDE_MERGE)",
                batches as f64 / frames,
                saved as f64 / frames,
            );
        }
        #[cfg(feature = "diagnostics")]
        {
            let [largest, over] = GATHER_ASKED.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
            tracing::debug!(
                "FinalGather 1D requests sampled on list reuse before clamping: largest {largest} groups, {over} above the {} group limit",
                crate::indirect::SPLIT * crate::indirect::PART,
            );
        }
        {
            let n = CLAMP_NOTES.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
            tracing::debug!(
                "indirect records the clamp bounded per frame: for their own execution {:.1}, the counts of {:.2} of them \
                 changed (bounds or budget)",
                n[1],
                n[0],
            );
            // `LARP_CULL_TRACE` (off): the same interval's figures, at INFO.
            crate::culltrace::report(&crate::culltrace::Interval {
                frames,
                dropped: dropped_count,
                making: crate::pipeline::making(),
                budget_most_pct: spent as f64 * 100.0 / f64::from(crate::indirect::budget()),
                budget_full_runs: full,
                clamped: n[1],
                clamp_changed: n[0],
            });
        }
        {
            let m = |i: usize| crate::shadow::MAPPED[i].load(Ordering::Relaxed);
            let c = |i: usize| SCRATCH_ON_CARD[i].load(Ordering::Relaxed);
            tracing::debug!(
                "buffers in the card's memory that the CPU maps (GPU upload heaps), since the start: windows outside buffers \
                 {} MB alive ({} made, {} left in the PC's memory for room), {} declarations of \
                 shader writes to them (the CPU reads those over the bus); list scratch {} chunks {} MB",
                m(0) >> 20,
                m(1),
                m(2),
                m(3),
                c(0),
                c(1) >> 20
            );
            let r = crate::shadow::MAPPED_READ.each_ref().map(|r| r.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
            tracing::debug!(
                "  read by the CPU from copies mapped in the card's memory (write-combined, over the bus; each megabyte \
                 costs some tens of milliseconds), MB per frame: snapshots of declared ranges {:.3}, the compare after \
                 the card {:.3}, the landing's merges {:.3}, diagnostics {:.3}",
                r[0],
                r[1],
                r[3],
                r[4],
            );
        }
        {
            let r = crate::shadow::RACE.each_ref().map(|r| r.swap(0, Ordering::Relaxed));
            tracing::debug!(
                "  shader-written bytes at risk since the last line (each kind warned the first 8 times): declared ranges \
                 released while a flight in the air still declared them {} (diagnostics builds), released twice by one \
                 landing {}, snapshots given back with parts not yet taken {}, compares or merges that \
                 found no snapshot {}, merges left with title memory not there {}; snapshot parts taken {}; \
                 4 KiB pieces of our writes into title memory that failed {}",
                r[0],
                r[1],
                r[2],
                r[4],
                r[5],
                r[6],
                r[7],
            );
        }
        late_line(frames);
        #[cfg(feature = "diagnostics")]
        crate::queues::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::safecopy::steps_line(frames);
        #[cfg(feature = "diagnostics")]
        crate::fillclose::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::constcheck::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::passrec::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::descriptor::host::drawstat::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::descriptor::stage::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::list::dispatch_x_line(frames);
        #[cfg(feature = "diagnostics")]
        crate::skinstat::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::nullviews::line(frames);
        crate::overlay::perf::second(card_clock_line(frames, ms), copy_mb);
        crate::hostmem::second();
        crate::heaps::second();
        crate::heapfeed::line(frames);
        crate::shadow::object_direct_line(frames);
        crate::bufobj::line(frames);
        copy_line(frames);
        presents_ahead_line();
        crate::shadow::back_line(frames);
        {
            let [passes, pieces, compares] = [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if passes + compares > 0.0 {
                tracing::debug!(
                    "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                     ranges were sent up, {compares:.0} compare passes"
                );
            }
        }
        {
            #[cfg(feature = "diagnostics")]
            crate::texture::unfed_line(frames);
            let [changes, waiting, under_way] = [0, 1, 2].map(|i| {
                crate::watch::REMAPS[i].swap(0, Ordering::Relaxed) as f64 / [1.0, 1e3, 1e3][i] / frames
            });
            if changes > 0.0 {
                let [maps, mapped, unmaps, unmapped, cuts, again, faults, late, section, place, singly, joined] =
                    crate::watch::VIEW_CALLS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
                tracing::debug!(
                    "changes of title memory's mapping per frame: {changes:.0}, {waiting:.1} ms of them waiting for reads in place, \
                     {under_way:.1} ms under way (each holds the bytes it changes); views mapped {maps:.1} showing {mapped:.1} \
                     pages, taken away {unmaps:.1} showing {unmapped:.1} pages, of them {cuts:.1} for a part only ({again:.1} \
                     pages mapped again) and {joined:.1} to be mapped again as part of a longer view; views that \
                     ended short of the pages asked for: {section:.1} at a page of another section, {place:.1} at a page not at the next place of the section, {singly:.1} pages \
                     mapped one by one over placeholders that would not join; title threads' faults in such a gap: \
                     {faults:.2} waited out, {late:.2} that found the address mapped again; views alive now {}",
                    crate::watch::VIEWS_ALIVE.load(Ordering::Relaxed)
                );
            }
            // The layer's allocator makes no such changes: its own line.
            crate::pager::line(frames);
            crate::mips::line(frames);
            crate::slotfree::line(frames);
            #[cfg(feature = "diagnostics")]
            crate::shows::line();
            #[cfg(feature = "diagnostics")]
            crate::tableslots::line(frames);
        }
        // Passes over the heap's buffer views for shaders that pick them by index.
        let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
        let picked_ms =
            crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
        let [picked_views, picked_copies] =
            [0, 1].map(|i| crate::draw::HEAP_PASS_VIEWS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Copies between depth textures and their colour twins, each way.
        let [twin_to_depth, twin_to_colour] =
            [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Depth planes drawn from their twins.
        let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        // Copies in the card's memory (`crate::shadow::cards`).
        let card = crate::shadow::card_stats();
        #[cfg(feature = "diagnostics")]
        let slow = crate::watch::slow_asks();
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            self.logged = std::time::Instant::now();
            let intervals = std::mem::take(&mut self.intervals);
            let submit_ahead_frames = std::mem::take(&mut self.submit_ahead_frames);
            // Counted since the last report, not over the last second only.
            let since = submit_ahead_frames.max(1) as f64;
            let small_taken: [f64; 2] = std::array::from_fn(|i| {
                crate::shadow::SMALL[1 + i].swap(0, Ordering::Relaxed) as f64 / since
            });
            let merge_settles: [f64; 4] = std::array::from_fn(|i| {
                crate::shadow::MERGE_SETTLES[i].swap(0, Ordering::Relaxed) as f64 / since
            });
            let heap_pass_why = [0, 1, 2, 3, 4]
                .map(|i| crate::draw::HEAP_PASS_WHY[i].swap(0, Ordering::Relaxed) as f64 / since);
            let freed_slots = [0, 1]
                .map(|i| crate::descriptor::host::FREED_SLOTS[i].swap(0, Ordering::Relaxed) as f64 / since);
            #[cfg(feature = "diagnostics")]
            let copy_stats_frames = std::mem::take(&mut self.copy_stats_frames) as f64;
            #[cfg(feature = "diagnostics")]
            self.plots.taken(&TAKEN_BY_LINES);
            let report = MeterReport {
                intervals,
                submit_ahead_frames,
                frames,
                fps,
                ms,
                cpu,
                copy_ms,
                copy_mb,
                gpu,
                back_ms,
                back_mb,
                draws,
                dropped,
                indirect,
                picked,
                picked_ms,
                picked_views,
                picked_copies,
                twin_to_depth,
                twin_to_colour,
                planes,
                card,
                small_taken,
                merge_settles,
                heap_pass_why,
                freed_slots,
                #[cfg(feature = "diagnostics")]
                copy_stats_frames,
                #[cfg(feature = "diagnostics")]
                slow,
                #[cfg(feature = "diagnostics")]
                drops,
            };
            if async_meter() {
                METER_REPORTS.send(Box::new(move |lost, aborted| report.emit(lost, aborted)));
            } else {
                static NEVER_ABORTED: AtomicBool = AtomicBool::new(false);
                report.emit(0, &NEVER_ABORTED);
            }
        }
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(caption) = &self.caption else { return };
        let text = format!(" | larp {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame");
        let mut text: Vec<u16> = caption.iter().copied().chain(text.encode_utf16()).collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("larp-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}
