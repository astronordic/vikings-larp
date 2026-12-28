//! Uploads of owned copies, and those still owed.

use super::*;

/// The taken buffer at `start` is released (`crate::wcheap`): out of the
/// table with its copy, which the lists that hold it keep alive. Returns
/// whether one was there.
pub(crate) fn let_go_taken(start: u64) -> bool {
    let gone: Vec<Option<Arc<Shadow>>> = {
        let mut map = buffers_mut();
        let keys: Vec<(u64, usize)> =
            map.range((start, 0)..=(start, usize::MAX)).filter(|(_, e)| e.taken).map(|(k, _)| *k).collect();
        let mut gone = Vec::new();
        for k in keys {
            let Some(e) = map.remove(&k) else { continue };
            map.radix_reindex(k);
            crate::descriptor::stage::changed(start, e.end);
            gone.push(e.shadow);
        }
        gone
    };
    let any = !gone.is_empty();
    for shadow in gone.into_iter().flatten() {
        crate::host::retire(shadow);
    }
    any
}

/// Why a taken buffer's or a buffer object's bytes go up from title
/// memory.
#[derive(Clone, Copy)]
pub(crate) enum Upload {
    /// Its initial data, or a write lock closed before its copy was made
    /// (a buffer object: its first use).
    First,
    /// A write lock closed.
    Written,
    /// A readback object's CPU write, found at a lock's close
    /// (`crate::copyback`, which counts it).
    Readback,
}

/// An upload of title memory to a copy in the card's memory, waiting for
/// the next submission ([`owned_sends`]): the caller copies `len` bytes
/// from `offset` in `upload` to the start of `copy` ([`OwnedSend::at`] of
/// its buffer) ahead of the submission's lists.
pub(crate) struct OwnedSend {
    pub(crate) copy: Arc<Shadow>,
    pub(crate) upload: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) len: u64,
    /// The upload arena it was cut from (`crate::staging::Piece`); none for
    /// a buffer of its own, which the caller retires once it is on the queue.
    pub(super) arena: Option<usize>,
}

impl OwnedSend {
    /// Whether `upload` is a buffer of its own (retired by the caller).
    pub(crate) fn own_buffer(&self) -> bool {
        self.arena.is_none()
    }

    /// Where the copy starts in its buffer: not at 0 for a slice of a
    /// shared one (`crate::directslab`).
    pub(crate) fn at(&self) -> u64 {
        self.copy.base_offset()
    }
}

/// The uploads waiting, and the upload memory they are cut from.
pub(super) struct Sends {
    pub(super) sends: Vec<OwnedSend>,
    pub(super) staging: crate::staging::Staging,
    /// Moved on by each take of `sends` ([`owned_sends`]). A close that
    /// copies its bytes with the lock let go is a writer of the generation
    /// it queued its upload in ([`OWNED_WRITERS`]).
    pub(super) generation: usize,
}

pub(super) static OWNED_SENDS: Mutex<Sends> = Mutex::new(Sends {
    sends: Vec::new(),
    staging: crate::staging::Staging::new("upload memory of buffer objects and taken buffers", crate::bufobj::upload_memory),
    generation: 0,
});

/// Uploads queued whose bytes are still being copied into their pieces of
/// upload memory, with [`OWNED_SENDS`] let go ([`owned_upload`]): how many,
/// by the parity of the generation they were queued in, and the takes
/// blocked for them. The shape is the fed heap's (`crate::heapfeed`, its
/// writers and `writers_done`). An upload is queued and its writer counted
/// in one section of the lock, and a take ends the generation in the
/// section that empties the list, so a take finds an upload in the list and
/// its writer in the generation it ends, or neither. Writers that enter
/// later count in the other parity until the next take, which begins only
/// when this one has returned (the submission lock): by then every writer
/// of this parity has left.
pub(super) struct Writers {
    pub(super) writing: [AtomicUsize; 2],
    /// Takes past the spin and yield phases, blocked on a count.
    pub(super) blocked: AtomicUsize,
    /// Since the last line: takes that waited for writers past the spin, and
    /// the microseconds they waited.
    pub(super) waited: [AtomicU64; 2],
}

pub(super) static OWNED_WRITERS: Writers = Writers::new();

/// A writer of [`Writers`], from its upload's queueing until its bytes are
/// all in the piece: it leaves when this is dropped.
pub(super) struct Writing<'a> {
    pub(super) writers: &'a Writers,
    pub(super) writing: &'a AtomicUsize,
}

impl Drop for Writing<'_> {
    fn drop(&mut self) {
        self.writers.leave(self.writing, crate::fence::wake_address);
    }
}

impl Writers {
    pub(super) const fn new() -> Writers {
        Writers {
            writing: [const { AtomicUsize::new(0) }; 2],
            blocked: AtomicUsize::new(0),
            waited: [const { AtomicU64::new(0) }; 2],
        }
    }

    /// With the uploads' lock held, in the section that queues the upload:
    /// its writer enters `generation`, the list's now.
    pub(super) fn enter(&self, generation: usize) -> Writing<'_> {
        let writing = &self.writing[generation & 1];
        lend::begin(writing);
        writing.fetch_add(1, Ordering::SeqCst);
        Writing { writers: self, writing }
    }

    /// A writer's bytes are all in its piece. In one order with a take's
    /// registration and its look at the count ([`Writers::wait`]): the last
    /// writer sees a blocked take, or the take sees the count at zero
    /// before it sleeps.
    pub(super) fn leave(&self, writing: &AtomicUsize, wake: impl FnOnce(*const std::ffi::c_void)) {
        if writing.fetch_sub(1, Ordering::SeqCst) == 1 && self.blocked.load(Ordering::SeqCst) != 0 {
            wake(writing.as_ptr().cast());
        }
        lend::end();
    }

    /// With the uploads' lock let go: until every writer of `generation`,
    /// which the caller's take ended, has left. Spins, then yields, then
    /// sleeps on the count so that a writer of lower priority gets to
    /// finish. With a priority to lend it ([`lend`]), no yields.
    pub(super) fn wait(&self, generation: usize) {
        let writing = &self.writing[generation & 1];
        let lends = lend::on();
        let yields = if lends { 0 } else { 256 };
        let mut spins = 0u32;
        let mut since = None;
        while writing.load(Ordering::SeqCst) != 0 {
            spins += 1;
            if spins < 64 {
                std::hint::spin_loop();
                continue;
            }
            since.get_or_insert_with(std::time::Instant::now);
            if spins < 64 + yields {
                std::thread::yield_now();
            } else {
                self.blocked.fetch_add(1, Ordering::SeqCst);
                let mut lent = lend::Lent::default();
                loop {
                    let count = writing.load(Ordering::SeqCst);
                    if count == 0 {
                        break;
                    }
                    if lends {
                        lent.lend(writing);
                    }
                    // SAFETY: both values are live, aligned and of one
                    // width for the call. Where address waits are missing
                    // this is the 1 ms sleep.
                    unsafe {
                        crate::fence::wait_on_address(
                            writing.as_ptr().cast(),
                            std::ptr::from_ref(&count).cast(),
                            size_of::<usize>(),
                            1,
                        );
                    }
                }
                self.blocked.fetch_sub(1, Ordering::SeqCst);
            }
        }
        if let Some(since) = since {
            let waited = since.elapsed();
            self.waited[0].fetch_add(1, Ordering::Relaxed);
            self.waited[1].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
            lend::waited(waited);
            if waited >= std::time::Duration::from_millis(2) {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        waited_ms = waited.as_secs_f64() * 1e3,
                        "buffer objects and taken buffers: a submission waited for closes still copying their bytes \
                         (said once; LARP_UNLOCK_COPY_OFFLOCK=0 copies them under the uploads' lock instead)"
                    );
                });
            }
        }
    }

    /// With the frame line: the takes that waited for writers, if any.
    pub(super) fn line(&self, frames: f64) {
        let [takes, us] = std::array::from_fn(|i| self.waited[i].swap(0, Ordering::Relaxed));
        if takes > 0 {
            tracing::debug!(
                "buffer objects and taken buffers: takes of their uploads that waited for closes still copying, per frame: \
                 {:.2} ({:.3} ms)",
                takes as f64 / frames,
                us as f64 / 1e3 / frames,
            );
        }
    }
}

/// `LARP_UNLOCK_COPY_OFFLOCK` (on unless `0`, `off` or `false`): a close
/// copies its bytes into its piece of upload memory with [`OWNED_SENDS`]
/// let go ([`owned_upload`]). Off, the cut, the read and the queueing are
/// one section of the lock, as before. Read once.
pub(super) fn copy_off_lock() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::draw::opt_flag("LARP_UNLOCK_COPY_OFFLOCK");
        if !on {
            tracing::info!(
                "buffer objects and taken buffers: a close's bytes are copied under the uploads' lock (LARP_UNLOCK_COPY_OFFLOCK=0)"
            );
        }
        on
    })
}

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let started = std::time::Instant::now();
    crate::copyslab::warm();
    crate::directslab::reclaim();
    let slabs = started.elapsed();
    crate::card_pool::trim(2);
    let pools = started.elapsed();
    let released = match OWNED_SENDS.try_lock() {
        Ok(mut sends) => sends.staging.trim(finished, now),
        Err(_) => Vec::new(),
    };
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "buffer objects: released idle upload arenas");
    }
    drop(released);
    let elapsed = started.elapsed();
    if elapsed.as_millis() >= 5 {
        tracing::info!(
            slabs_us = slabs.as_micros() as u64,
            card_pool_us = (pools - slabs).as_micros() as u64,
            uploads_us = (elapsed - pools).as_micros() as u64,
            "slow shadow upload trim"
        );
    }
}
/// Whether [`OWNED_SENDS`] may hold any (asked at every submission).
pub(super) static OWNED_WAITING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Uploads of taken buffers' bytes since the start, by [`Upload`]: count
/// and bytes each, then those that found no upload buffer.
pub(crate) static OWNED_UPLOADS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

pub(super) enum FirstRetry {
    Busy,
    Allocate(crate::staging::Want),
}

/// [`OWNED_SENDS`] taken for a copy's first upload ([`Upload::First`]) by
/// [`lookup`], with the piece of upload memory cut for it: under the table's
/// write lock, before the copy is stored in the table and before that lock
/// is let go. The caller stores the copy, lets the table go and queues the
/// upload ([`owned_upload_held`]). Another thread finds the copy only once
/// the table is let go, so its next submission ([`owned_sends`]) waits for
/// this lock and takes the upload, and a close's upload of the copy
/// ([`object_written`], [`taken_written`], [`readback_written`]) queues
/// behind it, with later bytes. A submission asks first whether any upload
/// waits ([`owned_sends_waiting`]): told so here, before the table is let
/// go.
///
/// The piece is cut here, before anything is stored: `Allocate` where upload
/// memory must be made first. The caller then stores nothing, lets both
/// locks go, makes it ([`crate::staging::Want::make`]) and tries the store
/// again with it (`made`), so that the copy is never in the table while its
/// first upload is not queued and [`OWNED_SENDS`] is free. What of `made`
/// is not used stays in it, for the caller to drop with no lock held.
///
/// Never wait for another upload's title read with BUFFERS locked.
/// A contended reservation releases the table before parking, then
/// revalidates the holder, class and pending upload on the next attempt.
pub(super) fn first_sends(
    len: u64,
    made: &mut Option<crate::staging::Made>,
) -> Result<(std::sync::MutexGuard<'static, Sends>, crate::staging::Piece), FirstRetry> {
    let mut sends = match OWNED_SENDS.try_lock() {
        Ok(sends) => sends,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return Err(FirstRetry::Busy),
    };
    let piece = sends.staging.cut_from(len, made).map_err(FirstRetry::Allocate)?;
    OWNED_WAITING.store(true, Ordering::Release);
    Ok((sends, piece))
}

#[cfg(test)]
#[test]
pub(super) fn first_upload_contention_defers_the_wait_until_after_map_unlock() {
    let _busy = OWNED_SENDS.lock().unwrap();
    let mut made = None;
    assert!(matches!(first_sends(256, &mut made), Err(FirstRetry::Busy)));
    assert!(made.is_none());
}

/// The bytes of title memory under the copy `shadow` (a taken buffer's, a
/// buffer object's), now, into upload memory that goes to the copy on the
/// card ahead of the next submission's lists ([`owned_sends`];
/// `Host::small_send`). Mapped objects serialize reads under their own
/// writer lock (including staged fallbacks). Ordinary closes of a copy
/// serialize on its own lock. A take waits only for writers already cut.
pub(super) fn owned_upload(shadow: &Arc<Shadow>, why: Upload) {
    if matches!(why, Upload::Written) && let Some(direct) = &shadow.object_direct {
        return objdirect::close(shadow, direct);
    }
    let off_lock = matches!(why, Upload::Written) && shadow.readback.is_none() && copy_off_lock();
    let _closing = off_lock.then(|| shadow.closing.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(test)]
    if off_lock {
        close_upload_tests::closing();
    }
    let mut made: Option<crate::staging::Made> = None;
    loop {
        let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
        match sends.staging.cut_from(shadow.len, &mut made) {
            Ok(piece) => {
                if off_lock {
                    let data = queue_owned(&mut sends, piece, shadow);
                    let writing = OWNED_WRITERS.enter(sends.generation);
                    drop(sends);
                    #[cfg(test)]
                    close_upload_tests::copying();
                    // SAFETY: this piece stays mapped and exclusively ours
                    // until the take waits for this generation's writers.
                    let into = unsafe { std::slice::from_raw_parts_mut(data, shadow.len as usize) };
                    fill_owned(shadow, why, into);
                    drop(writing);
                } else {
                    owned_upload_held(sends, piece, shadow, why);
                }
                // (Made for another length: dropped unlocked.)
                drop(made);
                return;
            }
            Err(want) => {
                drop(sends);
                drop(made.take());
                match make_for_close(want) {
                    Some(m) => made = Some(m),
                    None => {
                        owe(shadow, why);
                        no_upload(shadow);
                        return;
                    }
                }
            }
        }
    }
}

/// Copies in the table whose bytes found no upload memory at a lock's close:
/// they go up at a later frame ([`send_owed`]).
pub(super) static OWED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());
/// Whether [`OWED`] holds any (asked at every frame).
pub(super) static OWING: AtomicBool = AtomicBool::new(false);

/// Frames between two tries of [`send_owed`]: each asks Windows for memory.
pub(super) const OWED_PAUSE: u64 = 30;

/// Notes the copy `shadow` in [`OWED`]. Not a readback object's: the card may
/// write its copy before the bytes could go up, and they would replace that.
pub(super) fn owe(shadow: &Arc<Shadow>, why: Upload) {
    if matches!(why, Upload::Readback) {
        return;
    }
    let mut owed = OWED.lock().unwrap_or_else(|e| e.into_inner());
    if !owed.iter().any(|w| std::ptr::eq(w.as_ptr(), Arc::as_ptr(shadow))) {
        owed.push(Arc::downgrade(shadow));
    }
    OWING.store(true, Ordering::Release);
}

/// Gives up what is owed to `shadow`: shaders write the copy now, and the
/// title's whole bytes sent later would replace what they wrote.
pub(super) fn disown(shadow: &Shadow) {
    if OWING.load(Ordering::Acquire) {
        let mut owed = OWED.lock().unwrap_or_else(|e| e.into_inner());
        owed.retain(|w| !std::ptr::eq(w.as_ptr(), shadow));
    }
}

/// Once per frame (`frame`): what [`OWED`] holds goes up from title memory as
/// it is now, until one finds no memory again. A close since then sent bytes
/// as new, and these again do no harm. A copy that left the table is dropped.
pub(crate) fn send_owed(frame: u64) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if !OWING.load(Ordering::Acquire) || frame < NEXT.load(Ordering::Relaxed) {
        return;
    }
    let owed = {
        let mut owed = OWED.lock().unwrap_or_else(|e| e.into_inner());
        OWING.store(false, Ordering::Release);
        std::mem::take(&mut *owed)
    };
    let mut owed = owed.into_iter();
    for copy in owed.by_ref() {
        let Some(shadow) = copy.upgrade() else { continue };
        let start = shadow.start;
        let there = buffers()
            .range((start, 0)..=(start, usize::MAX))
            .any(|(_, e)| e.shadow.as_ref().is_some_and(|s| Arc::ptr_eq(s, &shadow)));
        if there {
            owned_upload(&shadow, Upload::Written);
        }
        if OWING.load(Ordering::Acquire) {
            break;
        }
    }
    let mut rest: Vec<_> = owed.collect();
    if OWING.load(Ordering::Acquire) {
        NEXT.store(frame + OWED_PAUSE, Ordering::Relaxed);
        OWED.lock().unwrap_or_else(|e| e.into_inner()).append(&mut rest);
    }
}

/// Upload memory for a close's upload, made with no lock held.
pub(super) fn make_for_close(want: crate::staging::Want) -> Option<crate::staging::Made> {
    #[cfg(test)]
    if first_upload_tests::refuse_close() {
        return None;
    }
    want.make_for_close()
}

/// No upload memory could be made for the copy `shadow`'s upload: its bytes
/// did not go up (counted; said at 1, 2, 4, 8 ...).
pub(super) fn no_upload(shadow: &Shadow) {
    if shadow.uploaded.is_some() {
        crate::bufobj::no_upload(shadow.start, shadow.len);
    } else if let Some(n) = crate::nth_said(&OWNED_UPLOADS[4]) {
        tracing::warn!(
            n,
            start = format_args!("{:#x}", shadow.start),
            len = shadow.len,
            "taken buffer: its bytes could not go up to its copy, no upload buffer (said at 1, 2, 4, 8 ...)"
        );
    }
}

/// The title memory `[start, start + len)` of an upload could not be read
/// whole: zeros go up for all of it (counted; said at 1, 2, 4, 8 ...).
#[cold]
pub(crate) fn unreadable(start: u64, len: u64) {
    static TIMES: AtomicU64 = AtomicU64::new(0);
    if let Some(n) = crate::nth_said(&TIMES) {
        tracing::warn!(
            n,
            start = format_args!("{start:#x}"),
            len,
            "host copy: title memory could not be read whole, zeros went up for it (said at 1, 2, 4, 8 ...)"
        );
    }
}

/// Both staging and direct mappings are write-combined. Read only from
/// title memory, including when recording diagnostics.
pub(super) fn write_object(object: &crate::bufobj::Object, why: crate::bufobj::Sent, into: &mut [u8]) {
    debug_assert_eq!(object.len, into.len());
    // Diagnostics builds' check hashes what goes up: read beside,
    // not from the upload memory (write-combined).
    #[cfg(feature = "diagnostics")]
    {
        let mut beside = Scratch::take(&OBJECT_BYTES);
        beside.resize(into.len(), 0);
        if !crate::host::read_title(object.start as *const u8, &mut beside) {
            beside.fill(0);
            unreadable(object.start as u64, object.len as u64);
        }
        into.copy_from_slice(&beside);
        crate::bufobj::sent(object, why, &beside);
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        if !crate::host::read_title(object.start as *const u8, into) {
            into.fill(0);
            unreadable(object.start as u64, object.len as u64);
        }
        crate::bufobj::sent(object, why, into);
    }
}

/// [`owned_upload`] with [`OWNED_SENDS`] held already (`sends`) and the
/// piece of upload memory cut in that same section (`piece`, of
/// `shadow.len` bytes at least).
pub(super) fn owned_upload_held(
    mut sends: std::sync::MutexGuard<'static, Sends>,
    piece: crate::staging::Piece,
    shadow: &Arc<Shadow>,
    why: Upload,
) {
    if let Some(direct) = &shadow.object_direct {
        debug_assert!(matches!(why, Upload::First));
        return objdirect::stage_first(shadow, direct, sends, piece);
    }
    let data = queue_owned(&mut sends, piece, shadow);
    // SAFETY: the upload memory's mapping, exclusively held under OWNED_SENDS.
    let into = unsafe { std::slice::from_raw_parts_mut(data, shadow.len as usize) };
    fill_owned(shadow, why, into);
}

pub(super) fn queue_owned(sends: &mut Sends, piece: crate::staging::Piece, shadow: &Arc<Shadow>) -> *mut u8 {
    let len = shadow.len;
    let crate::staging::Piece { buffer: upload, offset, data, arena } = piece;
    sends.sends.push(OwnedSend { copy: shadow.clone(), upload, offset, len, arena });
    OWNED_WAITING.store(true, Ordering::Release);
    data
}

pub(super) fn fill_owned(shadow: &Shadow, why: Upload, into: &mut [u8]) {
    let len = shadow.len;
    match &shadow.uploaded {
        Some(object) => {
            let why = match why {
                Upload::First => crate::bufobj::Sent::First,
                Upload::Written | Upload::Readback => crate::bufobj::Sent::Close,
            };
            write_object(object, why, into);
        }
        None => {
            // A readback object: what goes up is what the layer left on the
            // card, hashed beside (the upload memory is write-combined).
            if let Some(rb) = &shadow.readback {
                let mut beside = vec![0u8; len as usize];
                if !crate::host::read_title(shadow.start as *const u8, &mut beside) {
                    beside.fill(0);
                    unreadable(shadow.start, len);
                }
                into.copy_from_slice(&beside);
                crate::copyback::readbacks::sent_up(rb, &beside);
            } else if !crate::host::read_title(shadow.start as *const u8, into) {
                // A page not readable reads as zeros.
                into.fill(0);
                unreadable(shadow.start, len);
            }
            if !matches!(why, Upload::Readback) {
                let i = why as usize * 2;
                OWNED_UPLOADS[i].fetch_add(1, Ordering::Relaxed);
                OWNED_UPLOADS[i + 1].fetch_add(len, Ordering::Relaxed);
            }
        }
    }
}

/// Whether uploads of taken buffers or buffer objects wait for a
/// submission ([`owned_sends`]).
pub(crate) fn owned_sends_waiting() -> bool {
    OWNED_WAITING.load(Ordering::Acquire)
}

/// The uploads waiting, in the order they were made, taken by submission
/// `number`: the caller copies each ahead of the submission's lists and
/// retires the upload buffers of their own once they are on the queue. The
/// arenas they were cut from are used again once that submission has
/// finished.
pub(crate) fn owned_sends(number: u64) -> Vec<OwnedSend> {
    let mut s = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
    OWNED_WAITING.store(false, Ordering::Release);
    let mut sends = std::mem::take(&mut s.sends);
    for send in &sends {
        if number != 0 {
            s.staging.taken(send.arena, number);
        }
        objdirect::taken(send, number);
    }
    let generation = s.generation;
    s.generation = generation.wrapping_add(1);
    drop(s);
    OWNED_WRITERS.wait(generation);
    // A nonzero submission holds the arenas behind its fence until
    // after these waits. Test drains have no fence, so release last.
    let mut identical = false;
    for send in &sends {
        objdirect::wait_staged(&send.copy);
        identical |= send.len == 0 && send.copy.object_direct.is_some();
    }
    if number == 0 {
        let mut s = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
        for send in &sends {
            s.staging.taken(send.arena, 0);
        }
        return sends;
    }
    if identical {
        // No GPU command reads the omitted slice. Keep the destination
        // alive as for a real send and never emit a zero-size D3D copy.
        for send in sends.extract_if(.., |s| s.len == 0 && s.copy.object_direct.is_some()) {
            crate::host::retire(send.copy);
        }
    }
    // The slices of one shared buffer are uploads to one destination, in
    // the order they were made, as any other's.
    sends
}

/// `heapfeed::cut`'s second epoch bump for object-direct writes: under
/// `OWNED_SENDS`, so a write entering its epoch under the same lock
/// (`objdirect::close`) is either counted in an epoch the cut waits for
/// or enters the next one (decided after the cut, hence covered by the
/// post-cut gate). `heapfeed::cut` calls this after its own cut.
pub(crate) fn cut_objdirect_epoch() -> u64 {
    let _sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
    crate::heapfeed::bump_direct_epoch()
}

pub(super) fn insert_entry<S>(
    map: &mut BTreeMap<(u64, usize), Entry<S>>,
    key: (u64, usize),
    entry: Entry<S>,
    told: &mut u64,
    stale: &mut Vec<S>,
) {
    if let Some(old) = map.insert(key, entry) {
        *told = (*told).max(old.end);
        stale.extend(old.shadow);
    }
}
