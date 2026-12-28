//! Thread priority while a phase is recorded.

use super::*;

/// Parses `LARP_SUBRENDER_BOOST_PRIORITY`, the priority critical-path phases
/// (see [`BoostScope`]) run at. Defaults to `above` (+1) so
/// critical recording stays ahead of background work while staying strictly
/// below Opus/DSP audio workers (`HIGHEST`, +2) and XMA/mixer (`TIME_CRITICAL`,
/// +15), and without preempting `Host::submit` / `thin` on <=16T CPUs.
/// Set `0`/`off` to disable, `highest` (+2) / `critical` (+15) on request,
/// or `all` to boost every lighting part but C at `above` (legacy scope).
pub(super) fn parse_boost_priority(val: Option<&str>) -> Option<i32> {
    match val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "none" | "normal") => None,
        Some("above" | "above_normal" | "1" | "all") => Some(THREAD_PRIORITY_ABOVE_NORMAL),
        Some("highest" | "2") => Some(THREAD_PRIORITY_HIGHEST),
        Some("critical" | "time_critical" | "15") => Some(THREAD_PRIORITY_TIME_CRITICAL),
        _ => Some(THREAD_PRIORITY_ABOVE_NORMAL),
    }
}

/// Which phases a worker boosts for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BoostScope {
    /// Only the producers the rest of the frame waits on: four-way Part A2,
    /// the 2/3-way Part A (the `PAST_46` producer when there is no A2),
    /// unsplit lighting (its whole critical path on one thread) and RT
    /// `phase=78`. Four-way A1 and Part B run at `NORMAL`, so at most two
    /// boosted subrender threads preempt `Host::submit` / `larp-list-*`.
    Producers,
    /// Every lighting part but C, plus RT `phase=78` (`LARP_SUBRENDER_BOOST_PRIORITY=all`).
    All,
}

pub(super) fn parse_boost_scope(val: Option<&str>) -> BoostScope {
    match val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("all") => BoostScope::All,
        _ => BoostScope::Producers,
    }
}

pub(super) fn boost_priority() -> Option<i32> {
    boost_config().0
}

pub(super) fn boost_scope() -> BoostScope {
    boost_config().1
}

pub(super) fn boost_config() -> (Option<i32>, BoostScope) {
    static CONFIG: OnceLock<(Option<i32>, BoostScope)> = OnceLock::new();
    *CONFIG.get_or_init(|| {
        let val = std::env::var("LARP_SUBRENDER_BOOST_PRIORITY").ok();
        let (priority, scope) = (parse_boost_priority(val.as_deref()), parse_boost_scope(val.as_deref()));
        tracing::info!(?priority, ?scope, "perf: critical-path subrender priority boost (LARP_SUBRENDER_BOOST_PRIORITY)");
        (priority, scope)
    })
}

/// Whether a worker about to run `kind` (lighting set tier `tier`) boosts.
/// `lighting` / `rt` are `LARP_LIGHTING_BOOST` / `LARP_RT_PHASE_BOOST`.
pub(super) fn boost_wanted(kind: ExecKind, tier: u8, lighting: bool, rt: bool, scope: BoostScope) -> bool {
    if kind.rt_bvh {
        return rt;
    }
    if !lighting {
        return false;
    }
    match (scope, kind.light) {
        (_, 0 | 3) => false,
        (BoostScope::All, _) => true,
        // A2, unsplit lighting, and Part A when it is the producer (no A2).
        (BoostScope::Producers, 5 | 4) => true,
        (BoostScope::Producers, 1) => tier != 4,
        (BoostScope::Producers, _) => false,
    }
}

/// The priority to restore after a boost to `target`, or `None` when no
/// boost is due: the old priority is unknown (`GetThreadPriority` failed) or
/// already at least `target` (never lowered).
pub(super) fn boost_from(old: i32, target: i32) -> Option<i32> {
    (old != THREAD_PRIORITY_ERROR_RETURN && old < target).then_some(old)
}

/// Boosts the current thread to [`boost_priority`] if it runs lower, returning
/// its previous priority only when the boost took effect, so the caller
/// restores exactly what it changed.
#[inline]
pub(super) fn boost_current_thread_priority() -> Option<i32> {
    // SAFETY: Win32 pseudo-handle for the calling thread.
    unsafe {
        let target = boost_priority()?;
        let h = GetCurrentThread();
        let old = boost_from(GetThreadPriority(h), target)?;
        if SetThreadPriority(h, target) != 0 {
            Some(old)
        } else {
            static FAILED: AtomicBool = AtomicBool::new(false);
            if !FAILED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    "subrender: SetThreadPriority({target}) failed: {}; critical-path boost skipped",
                    std::io::Error::last_os_error()
                );
            }
            None
        }
    }
}

#[inline]
pub(super) fn restore_current_thread_priority(old: Option<i32>) {
    if let Some(old) = old {
        // SAFETY: Win32 pseudo-handle for the calling thread.
        let ok = unsafe { SetThreadPriority(GetCurrentThread(), old) } != 0;
        if !ok {
            static FAILED: AtomicBool = AtomicBool::new(false);
            if !FAILED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    "subrender: restoring thread priority {old} failed: {}",
                    std::io::Error::last_os_error()
                );
            }
        }
    }
}

/// What a worker is about to run.
/// `light`: 0 = other, 1 = Part A / A1, 2 = Part B, 3 = Part C, 4 = lighting unsplit, 5 = Part A2 (4-way).
/// `p11`:   0 = other, 1 = P11 Part A, 2 = P11 Part B, 3 = P11 unsplit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ExecKind {
    pub(super) light: u8,
    pub(super) p11: u8,
    pub(super) rt_bvh: bool,
}

/// Classifies the phase a worker is about to run: the injected parts by
/// their static address, and Part A of either split only for the exact
/// instance injected this frame (taken here, so at most once). Any other
/// instance of the same phase function runs unsplit: it neither skips its
/// second half nor signals the split's waiters.
pub(super) fn classify_exec_phase(phase: usize, fn_rva: usize, pid: u32) -> ExecKind {
    let mut kind = ExecKind::default();
    if phase == PART_A2_PHASE.addr() {
        kind.light = 5;
    } else if phase == PART_B_PHASE.addr() {
        kind.light = 2;
    } else if phase == PART_C_PHASE.addr() {
        kind.light = 3;
    } else if phase == P11_B_PHASE.addr() {
        kind.p11 = 2;
    } else if take_split_source(&LIGHT_SRC_PHASE, phase) {
        kind.light = 1;
    } else if take_split_source(&P11_SRC_PHASE, phase) {
        kind.p11 = 1;
    } else if fn_rva == 0x015B_4AA0 {
        kind.light = 4;
    } else if fn_rva == 0x0125_8AD0 {
        kind.p11 = 3;
    } else if pid == 0x4E && fn_rva == 0x0093_CD10 {
        kind.rt_bvh = true;
    }
    kind
}

/// The `LIGHT_IN_FLIGHT` / `P11_IN_FLIGHT` bit of a split part (0 if none).
pub(super) fn split_part_bits(kind: ExecKind) -> (u32, u32) {
    let light = match kind.light {
        1 => LIGHT_PART_A,
        2 => LIGHT_PART_B,
        3 => LIGHT_PART_C,
        5 => LIGHT_PART_A2,
        _ => 0,
    };
    let p11 = match kind.p11 {
        1 => P11_PART_A,
        2 => P11_PART_B,
        _ => 0,
    };
    (light, p11)
}

/// Replaces `0x43c430f: call 0x43c4370` in the subrender worker loop so the
/// critical-path producers (`Part A2`, or Part A without A2, and RT BVH
/// `phase=78`; every part but C with `LARP_SUBRENDER_BOOST_PRIORITY=all`)
/// run at the boost priority (`THREAD_PRIORITY_ABOVE_NORMAL` by default), track
/// split roles / profiling cleanly, release each split part's in-flight bit
/// after its last signal, and feed the live dynamic EMA LPT table.
pub(super) extern "system" fn lpt_exec_task(task: usize, gctx: usize, async_ctx: usize) -> u64 {
    let base = LPT_BASE.load(Ordering::Relaxed);
    let mut kind = ExecKind::default();
    let mut ema_slot: Option<usize> = None;
    if task != 0 && base != 0 {
        // SAFETY: `task` is a live record in `[0x9c3be60..]`; `[task]` is the phase object.
        unsafe {
            let phase = (task as *const usize).read();
            if phase != 0 {
                let fn_ptr = ((phase + 0x08) as *const usize).read();
                let pid = ((phase + 0x1C) as *const u32).read();
                let fn_rva = fn_ptr.wrapping_sub(base);
                kind = classify_exec_phase(phase, fn_rva, pid);
                if matches!(lpt_mode(), LptMode::Dynamic | LptMode::All) {
                    let seed = match (kind.light, kind.p11) {
                        (1, _) => PhaseSeedKind::LightA,
                        (2, _) => PhaseSeedKind::LightB,
                        (3, _) => PhaseSeedKind::LightC,
                        (5, _) => PhaseSeedKind::LightA2,
                        (_, 1) => PhaseSeedKind::P11A,
                        (_, 2) => PhaseSeedKind::P11B,
                        _ => PhaseSeedKind::Normal,
                    };
                    ema_slot = Some(lpt_ema_slot(seed, fn_rva, pid));
                }
            }
        }
    }
    let (light_kind, p11_kind, is_rt_bvh) = (kind.light, kind.p11, kind.rt_bvh);
    let (light_part, p11_part) = split_part_bits(kind);
    let is_lighting = light_kind != 0;
    // The tier of the set this part belongs to, fixed when the set was injected.
    let tier = if light_part != 0 { LIGHT_TIER.load(Ordering::Acquire) } else { 0 };
    let is_4way = tier == 4;
    let wants_boost = (is_rt_bvh || is_lighting)
        && boost_wanted(
            kind,
            tier,
            is_lighting && lighting_boost_enabled(),
            is_rt_bvh && rt_phase_boost_enabled(),
            boost_scope(),
        );
    let prev_prio = if wants_boost {
        boost_current_thread_priority()
    } else {
        None
    };

    if is_lighting {
        let tls_role = match light_kind {
            1 => 1,
            2 => 2,
            3 => 3,
            5 => 4,
            _ => 0,
        };
        TLS_LIGHT_ROLE.with(|c| c.set(tls_role));
        TLS_LIGHT_TIER.with(|c| c.set(tier));
        TLS_LIGHT_EPOCH.with(|c| c.set(SPLIT_EPOCH.load(Ordering::Acquire)));
        if light_kind == 1 && is_4way {
            light_claim_part_a1();
        }
    } else if p11_kind != 0 {
        if p11_kind == 1 {
            // `subrender_exec_task` runs right after `0x43c42f1` cleared `dep_sem`.
            p11_signal_ready();
        } else if p11_kind == 2 {
            p11_wait_ready();
        }
        let p11_role = if p11_kind == 1 || p11_kind == 2 { p11_kind } else { 0 };
        TLS_P11_ROLE.with(|c| c.set(p11_role));
    }

    let t0 = if ema_slot.is_some() || ((is_lighting || p11_kind != 0) && lighting_prof_enabled()) {
        light_prof_now_us()
    } else {
        0
    };

    if light_kind == 2 {
        TLS_B_BLOCKED_US.with(|wait| wait.set(0));
    } else if light_kind == 3 {
        TLS_C_BLOCKED_US.with(|wait| wait.set(0));
    }

    // SAFETY: `base + 0x43c4370` is `subrender_exec_task`.
    let exec: extern "system" fn(usize, usize, usize) -> u64 = unsafe { std::mem::transmute(base + 0x43C_4370) };
    let res = exec(task, gctx, async_ctx);

    let dt = if t0 != 0 { light_prof_now_us().saturating_sub(t0) } else { 0 };
    if let Some(slot) = ema_slot {
        // Exclude condvar sync wait from LPT's work-duration EMA; otherwise a
        // waiting Part B or Part C looks heavier than Part A2 and gets hoisted
        // ahead of its producer in a self-reinforcing convoy.
        let blocked = match light_kind {
            2 => TLS_B_BLOCKED_US.with(Cell::get),
            3 => TLS_C_BLOCKED_US.with(Cell::get),
            _ => 0,
        };
        let elapsed = dt.saturating_sub(blocked);
        lpt_ema_update(slot, elapsed.min(u64::from(u32::MAX)) as u32);
    }

    if is_lighting {
        // Release waiters even when a task returned without reaching its marker.
        if light_kind == 1 && is_4way {
            light_signal_part_a1_done();
        } else if light_kind == 1 || light_kind == 5 {
            light_signal_part_a_done();
        } else if light_kind == 2 {
            light_signal_part_b_done();
        }
        TLS_LIGHT_ROLE.with(|c| c.set(0));
        TLS_LIGHT_TIER.with(|c| c.set(0));
        if light_part != 0 {
            // Last: every signal of this part is out, so the next frame may
            // reuse the static phases and reset the sync state.
            release_split_part(&LIGHT_IN_FLIGHT, light_part);
        }

        if lighting_prof_enabled() && dt >= 1000 {
            if light_kind == 5 {
                LIGHT_PROF_A2_US.fetch_add(dt, Ordering::Relaxed);
            } else if light_kind == 2 {
                LIGHT_PROF_B_US.fetch_add(dt, Ordering::Relaxed);
            } else if light_kind == 3 {
                LIGHT_PROF_C_US.fetch_add(dt, Ordering::Relaxed);
            } else {
                LIGHT_PROF_A_US.fetch_add(dt, Ordering::Relaxed);
                let fr = LIGHT_PROF_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
                if fr % 120 == 0 {
                    let a_ms = LIGHT_PROF_A_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let a2_ms = LIGHT_PROF_A2_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let b_ms = LIGHT_PROF_B_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let c_ms = LIGHT_PROF_C_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let wb_ms = LIGHT_PROF_B_WAIT_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let wc_ms = LIGHT_PROF_C_WAIT_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    tracing::info!(
                        "LIGHTING_SPLIT_PROF (120fr): partA1={a_ms:.2}ms partA2={a2_ms:.2}ms partB={b_ms:.2}ms(wait={wb_ms:.2}ms) partC={c_ms:.2}ms(wait4e={wc_ms:.2}ms)"
                    );
                }
            }
        }
    } else if p11_kind != 0 {
        TLS_P11_ROLE.with(|c| c.set(0));
        if p11_part != 0 {
            release_split_part(&P11_IN_FLIGHT, p11_part);
        }
        if lighting_prof_enabled() && dt >= 500 {
            if p11_kind == 2 {
                P11_PROF_B_US.fetch_add(dt, Ordering::Relaxed);
            } else {
                P11_PROF_A_US.fetch_add(dt, Ordering::Relaxed);
                let fr = P11_PROF_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
                if fr % 120 == 0 {
                    let a_ms = P11_PROF_A_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let b_ms = P11_PROF_B_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    tracing::info!("P11_SPLIT_PROF (120fr): p11A={a_ms:.2}ms p11B={b_ms:.2}ms");
                }
            }
        }
    }
    restore_current_thread_priority(prev_prio);
    if TLS_DYN_HOISTED.with(|c| c.replace(false)) {
        release_credit(&ACTIVE_DYN_HOISTED.0);
    }
    res
}
