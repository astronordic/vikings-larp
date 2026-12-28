//! Upload memory for textures, in arenas that are used again.

use super::*;

#[derive(Default)]
pub(super) struct Queue {
    pub(super) uploads: Vec<Pending>,
    /// Title slots the events wrote, to make at the drain.
    pub(super) mirrors: Vec<u64>,
    /// Title slots showing a texture whose levels with bytes changed, made
    /// again at the drain after its copy (`LARP_FILLED_LEVELS`).
    pub(super) remakes: Vec<u64>,
    /// Title slots to make null at the drain if their host slot still shows
    /// that texture (its memory was released).
    pub(super) unbind: Vec<(u64, Arc<Hosted>)>,
    /// Upload bytes waiting, including in-flight worker reservations.
    pub(super) bytes: u64,
    pub(super) bytes_epoch: u64,
    pub(super) arena: Option<Arena>,
    pub(super) last_cut: Option<std::time::Instant>,
    /// Arenas made and not cut from yet, for the next that is short of room
    /// (`LARP_UPLOAD_ARENA_SHARED`, [`upload_then`]).
    pub(super) spares: Vec<Arena>,
    /// A thread (or the arena thread, [`make_ahead`]) is making an arena:
    /// a cut short of room waits for it rather than making one of its own.
    pub(super) making: bool,
    /// When the host last refused an arena: for [`SHORT_MS`] none is asked
    /// for, and small uploads get buffers of their own at once.
    pub(super) arena_refused: Option<std::time::Instant>,
}
// SAFETY: D3D12 objects are free-threaded; the arena's mapping is written
// only by the thread that cut the piece.
unsafe impl Send for Queue {}

/// Upload memory a cut lacks ([`Queue::cut`]): a buffer of its own of
/// that many bytes, or a new arena.
pub(super) enum Want {
    Own(u64),
    Arena,
}

/// Upload memory made for a [`Want`], with no lock held ([`make_upload`]).
pub(super) enum Made {
    Own(ID3D12Resource, *mut u8),
    Arena(Arena),
}

/// The upload buffer, offset and mapped CPU pointer for a cut.
pub(super) type Cut = (ID3D12Resource, u64, *mut u8);

/// The upload memory `want` asks for. Called with no lock held: a creation
/// is a driver call.
pub(super) fn make_upload(want: Want) -> Option<Made> {
    let host = crate::host::host()?;
    Some(match want {
        Want::Own(len) => {
            let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, len)?;
            Made::Own(buffer, data)
        }
        Want::Arena => {
            let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, ARENA)?;
            crate::host::name(&buffer, || "texture events' upload memory".into());
            Made::Arena(Arena { buffer, data, used: 0 })
        }
    })
}

impl Queue {
    // upload_then rechecks this under QUEUE after every arena wait.
    pub(super) fn may_upload(&self, late: &Late, by_drain: bool, len: u64, bound: u64) -> bool {
        (by_drain || self.bytes == 0 || self.bytes.saturating_add(len) <= bound)
            && matches!(*late.state(), Bytes::Reading)
    }

    pub(super) fn charge(&mut self, bytes: u64) -> UploadCharge {
        self.bytes += bytes;
        UploadCharge { bytes, epoch: self.bytes_epoch }
    }

    pub(super) fn refund(&mut self, charge: UploadCharge) {
        if charge.epoch == self.bytes_epoch {
            debug_assert!(self.bytes >= charge.bytes, "upload refund exceeds the queued bytes");
            self.bytes = self.bytes.saturating_sub(charge.bytes);
        }
    }

    pub(super) fn clear_bytes(&mut self) {
        self.bytes = 0;
        self.bytes_epoch = self.bytes_epoch.wrapping_add(1);
    }

    // Uploads only append until taken as a whole. A competing take can
    // replace the entire queue, so validate the last event by identity.
    pub(super) fn after_read(&self, read: &Option<(usize, Arc<Late>)>) -> &[Pending] {
        if let Some((last, event)) = read
            && self.uploads.get(*last).is_some_and(|p| Arc::ptr_eq(&p.late, event))
        {
            return &self.uploads[last + 1..];
        }
        &self.uploads
    }

    // Under the registry lock, give both readers the same order, including
    // uploads the worker must wait for without reading.
    pub(super) fn enqueue(&mut self, late: Arc<Late>, frame: u64, shards: &[Arc<Shard>]) {
        late.hosted.queued.fetch_add(1, Relaxed);
        self.uploads.push(Pending { late: late.clone(), frame });
        if !shards.is_empty() {
            shards[shard_index(late.address, shards.len())].push(late);
        }
    }

    /// The uploads, for a drain. One the host had no upload memory for
    /// ([`Late::short`]) is queued once more, unless its texture left the
    /// registry or a later upload here brings the same levels. (Under the
    /// queue's lock: a release of its memory takes the texture out of the
    /// registry first and then looks for its uploads here.)
    pub(super) fn take_uploads(&mut self) -> Vec<Pending> {
        let taken = std::mem::take(&mut self.uploads);
        for (i, p) in taken.iter().enumerate() {
            let hosted = &p.late.hosted;
            if p.late.short.load(Relaxed)
                && !hosted.left.load(Relaxed)
                && !taken[i + 1..].iter().any(|later| Arc::ptr_eq(&later.late.hosted, hosted))
            {
                hosted.queued.fetch_add(1, Relaxed);
                self.uploads.push(Pending { late: p.late.again(), frame: p.frame });
            }
        }
        taken
    }

    /// `len` bytes of upload memory on [`PLACEMENT`], cut from the arena, or
    /// what must be made first. `made`, memory made for an earlier `Want` of
    /// the same `len`: a buffer of its own is taken, for any `len`; an arena replaces the
    /// current one only if that still lacks room. What is not used any more
    /// (the made arena, or the one it replaced) is handed back, to be let go
    /// after the lock.
    pub(super) fn cut(&mut self, len: u64, made: Option<Made>) -> Result<(Cut, Option<Made>), Want> {
        let made = match made {
            Some(Made::Own(buffer, data)) => return Ok(((buffer, 0, data), None)),
            _ if len > OWN_UPLOAD => return Err(Want::Own(len)),
            made => made,
        };
        let len = len.next_multiple_of(PLACEMENT);
        let spare = if self.arena.as_ref().is_none_or(|a| a.used + len > ARENA) {
            match made {
                Some(Made::Arena(a)) => self.arena.replace(a).map(Made::Arena),
                _ => return Err(Want::Arena),
            }
        } else {
            made
        };
        let a = self.arena.as_mut().ok_or(Want::Arena)?;
        let at = a.used;
        a.used += len;
        if self.last_cut.is_none() && self.spares.len() >= SPARES {
            DRAIN_AT.store(0, Release);
        }
        self.last_cut = Some(std::time::Instant::now());
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Ok(((a.buffer.clone(), at, unsafe { a.data.add(at as usize) }), spare))
    }
}

pub(super) static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);
// Published under QUEUE. All event mutations use with_queue. Arena cuts
// and spare creation also run directly under QUEUE, so either can arm
// maintenance independently of the event producers.
// Zero means work now, MAX means no work. A finite deadline avoids
// reacquiring QUEUE every submission just to check an idle arena's age.
// A later cut may postpone trimming. take always rechecks under the lock.
pub(super) static DRAIN_AT: AtomicU64 = AtomicU64::new(u64::MAX);

pub(super) fn arena_tick(at: std::time::Instant) -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    at.saturating_duration_since(*START.get_or_init(|| at)).as_millis() as u64
}

pub(super) fn trim_at(last_cut: Option<std::time::Instant>, spares: usize) -> u64 {
    match last_cut {
        Some(last) if spares >= SPARES => arena_tick(last) + ARENA_IDLE.as_millis() as u64,
        _ => u64::MAX,
    }
}

impl Queue {
    pub(super) fn drain_at(&self) -> u64 {
        if !self.uploads.is_empty() || !self.mirrors.is_empty() || !self.unbind.is_empty() || !self.remakes.is_empty() {
            return 0;
        }
        trim_at(self.last_cut, self.spares.len())
    }
}

/// Spare arenas kept at most ([`Queue::spares`]): each holds 32 MiB of a
/// heap of upload memory.
pub(super) const SPARES: usize = 2;
pub(super) const ARENA_IDLE: std::time::Duration = std::time::Duration::from_secs(10);

/// keep_spare already caps unused arenas at two. After a lull the
/// partially consumed arena also counts against that budget. Each cut
/// holds its own resource reference until the upload retires.
pub(super) fn trim_idle<T>(active: &mut Option<T>, spares: usize, idle: std::time::Duration) -> Option<T> {
    if spares >= SPARES && idle >= ARENA_IDLE { active.take() } else { None }
}

/// How long a cut short of room waits for another thread's arena before it
/// makes one itself (a creation that never ends must not stop the uploads).
pub(super) const ARENA_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// What a cut short of arena room does ([`upload_then`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Short {
    /// Installs a spare arena.
    Spare,
    /// Waits for the arena another thread is making.
    Wait,
    /// Makes the arena itself (and says so in [`Queue::making`]).
    Make,
}

/// [`Short`] for a queue with `spares` spare arenas, an arena being made
/// or not, after a wait that `waited_out` or not.
pub(super) fn short(spares: usize, making: bool, waited_out: bool) -> Short {
    if spares > 0 {
        Short::Spare
    } else if making && !waited_out {
        Short::Wait
    } else {
        Short::Make
    }
}

/// Begin refilling at one quarter of an arena. Once there is a spare,
/// top up to the limit regardless of the current cut position.
pub(super) fn ahead(used: Option<u64>, spares: usize, making: bool) -> bool {
    if making || spares >= SPARES {
        return false;
    }
    used.is_some_and(|used| spares > 0 || used > ARENA / 4)
}

impl Queue {
    pub(super) fn make_ahead(&mut self) -> bool {
        let go = crate::perf_flags::upload_arena_ahead()
            && ahead(self.arena.as_ref().map(|a| a.used), self.spares.len(), self.making);
        if go {
            self.making = true;
        }
        go
    }

    /// An arena made ([`make_upload`]) kept as a spare; one past
    /// [`SPARES`] is handed back, to be let go after the lock.
    pub(super) fn keep_spare(&mut self, arena: Arena) -> Option<Arena> {
        if self.spares.len() < SPARES {
            self.spares.push(arena);
            if self.last_cut.is_some() && self.spares.len() >= SPARES {
                DRAIN_AT.store(0, Release);
            }
            None
        } else {
            Some(arena)
        }
    }
}

/// Woken when an arena being made ([`Queue::making`]) is there or failed.
pub(super) static ARENA_MADE: std::sync::Condvar = std::sync::Condvar::new();

/// Reserve and publish an upload under one lock. Driver calls happen
/// outside it. After each unlock, recheck both the caller's condition and
/// the available space. An oversized upload always gets its own buffer.
pub(super) fn upload_then<R>(len: u64, may: impl Fn(&Queue) -> bool, then: impl FnOnce(&mut Queue, Cut) -> R) -> Option<R> {
    upload_then_if(len, true, may, then)
}

/// [`upload_then`]; without `may_make`, only of the memory there is.
pub(super) fn upload_then_if<R>(
    len: u64,
    may_make: bool,
    may: impl Fn(&Queue) -> bool,
    then: impl FnOnce(&mut Queue, Cut) -> R,
) -> Option<R> {
    upload_then_with(len, crate::perf_flags::upload_arena_shared(), !may_make, may, then, |want| {
        if !may_make {
            return None;
        }
        #[cfg(test)]
        if unfilled_tests::refused(matches!(want, Want::Arena)) {
            return None;
        }
        make_upload(want)
    })
}

/// `failed`: as after a creation that failed, no arena is made or waited for.
pub(super) fn upload_then_with<R>(
    len: u64,
    shared: bool,
    mut failed: bool,
    may: impl Fn(&Queue) -> bool,
    then: impl FnOnce(&mut Queue, Cut) -> R,
    mut make: impl FnMut(Want) -> Option<Made>,
) -> Option<R> {
    let mut waiting = None;
    // COM releases can enter the driver. Retire arenas after unlocking.
    let mut gone: Vec<Arena> = Vec::new();
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let want = loop {
        let q = g.get_or_insert_with(Queue::default);
        if !may(q) {
            drop(g);
            drop(gone);
            return None;
        }
        failed |= q.arena_refused.is_some_and(|at| at.elapsed().as_millis() < u128::from(SHORT_MS));
        match q.cut(len, None) {
            Ok((cut, _)) => {
                // Do not immediately repeat a refused allocation on the worker.
                let ahead = shared && !failed && q.make_ahead();
                let r = then(q, cut);
                drop(g);
                drop(gone);
                if ahead {
                    make_ahead();
                }
                return Some(r);
            }
            Err(want @ Want::Own(_)) => break want,
            Err(want) if !shared => break want,
            // A timed-out maker can finish alongside us. After failure take
            // any space it supplied, without waiting. Else a buffer of just
            // these bytes, which can still fit where an arena does not.
            Err(Want::Arena) if failed && q.spares.is_empty() => break Want::Own(len),
            Err(Want::Arena) => match short(
                q.spares.len(),
                q.making,
                waiting.get_or_insert_with(std::time::Instant::now).elapsed() >= ARENA_WAIT,
            ) {
                Short::Spare => {
                    let spare = q.spares.pop().expect("a spare arena");
                    gone.extend(q.arena.replace(spare));
                }
                Short::Wait => {
                    g = ARENA_MADE
                        .wait_timeout(g, std::time::Duration::from_millis(100))
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
                Short::Make => {
                    // Waited out another's making: this one is made beside
                    // it, and `making` stays the other's.
                    let mine = !q.making;
                    q.making = true;
                    drop(g);
                    let made = make(Want::Arena);
                    g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                    let q = g.get_or_insert_with(Queue::default);
                    if mine {
                        q.making = false;
                    }
                    if let Some(Made::Arena(arena)) = made {
                        q.arena_refused = None;
                        gone.extend(q.keep_spare(arena));
                    } else {
                        q.arena_refused = Some(std::time::Instant::now());
                        failed = true;
                    }
                    ARENA_MADE.notify_all();
                }
            },
        }
    };
    drop(g);
    drop(gone);
    // With sharing disabled, another caller can still install an arena.
    let made = make(want);
    if made.is_none() && len > OWN_UPLOAD {
        return None;
    }
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let q = g.get_or_insert_with(Queue::default);
    if !may(q) {
        drop(g);
        drop(made);
        return None;
    }
    let (cut, spare) = q.cut(len, made).ok()?;
    let r = then(q, cut);
    drop(g);
    drop(spare);
    Some(r)
}

/// Makes the next arena on the arena thread (started at the first), kept as
/// a spare ([`Queue::spares`]); [`Queue::making`] is set by the caller and
/// cleared here. Without the thread, nothing is made ahead.
pub(super) fn make_ahead() {
    static THREAD: OnceLock<Option<std::sync::mpsc::SyncSender<()>>> = OnceLock::new();
    let thread = THREAD.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::sync_channel::<()>(1);
        let work = move || {
            crate::host::frame_thread();
            for () in receive {
                let made = make_upload(Want::Arena);
                let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                let q = g.get_or_insert_with(Queue::default);
                q.making = false;
                let extra = match made {
                    Some(Made::Arena(arena)) => q.keep_spare(arena),
                    _ => None,
                };
                drop(g);
                ARENA_MADE.notify_all();
                drop(extra);
            }
        };
        match std::thread::Builder::new().name("larp-upload-arenas".into()).spawn(work) {
            Ok(_) => Some(send),
            Err(e) => {
                tracing::warn!("texture events: no arena thread, arenas are made when one runs out: {e}");
                None
            }
        }
    });
    let sent = thread.as_ref().is_some_and(|send| send.try_send(()).is_ok());
    if !sent {
        with_queue(|q| q.making = false);
        ARENA_MADE.notify_all();
    }
}

pub(super) fn with_queue<R>(f: impl FnOnce(&mut Queue) -> R) -> R {
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let q = g.get_or_insert_with(Queue::default);
    let result = f(q);
    DRAIN_AT.store(q.drain_at(), Release);
    result
}
