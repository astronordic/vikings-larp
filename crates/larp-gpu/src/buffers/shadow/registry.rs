//! All copies by address.

use super::*;

/// Diagnostics. Nothing here changes a copy or counts as a use of it.
#[cfg(feature = "diagnostics")]
impl Shadow {
    /// Where shaders find the copy: "card" (a card side), "mapped" (the
    /// card's memory the CPU maps), "fed" (the graphics heap fed in the
    /// card's memory),
    /// "pcw" and "pcb" (a window, a title buffer's copy, in the PC's
    /// memory).
    pub(crate) fn placement(&self) -> &'static str {
        if self.pieces {
            "pieces"
        } else if self.uploaded.is_some() {
            "uploaded"
        } else if self.fed {
            "fed"
        } else if self.owned {
            "owned"
        } else if self.card.is_some() {
            "card"
        } else if self.mapped {
            "mapped"
        } else if self.window {
            "pcw"
        } else {
            "pcb"
        }
    }
}

pub(super) struct Entry<S = Arc<Shadow>> {
    pub(super) end: u64,
    pub(super) shadow: Option<S>,
    /// A buffer of the write-combined heap the GPU owns (`crate::wcheap`):
    /// its copy is made in the card's memory, never from title memory.
    pub(super) taken: bool,
    /// Of such a buffer: title memory holds bytes the CPU wrote (initial
    /// data, a write lock closed) that go up to the copy once it is made.
    pub(super) upload: bool,
    /// A buffer object of `crate::bufobj`, in its class or not: while in
    /// the class its copy is [`Shadow::uploaded_copy`], made at its first
    /// use; once it has left the class, a mirrored copy.
    pub(super) object: Option<Arc<crate::bufobj::Object>>,
}

/// Title buffers by (start address, resource), with their copy once made.
/// Read by every lookup ([`find`]) of every recording thread; written where
/// an entry is registered, removed or reclassed, or its copy is made or let
/// go.
pub(super) static BUFFERS: RwLock<BTreeMap<(u64, usize), Entry>> = RwLock::new(BTreeMap::new());

pub(super) type Buffers = BTreeMap<(u64, usize), Entry>;

pub(super) fn buffers() -> std::sync::RwLockReadGuard<'static, Buffers> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn buffers_mut() -> BuffersMut {
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    buffers_locked(map)
}

pub(super) fn buffers_locked(map: std::sync::RwLockWriteGuard<'static, Buffers>) -> BuffersMut {
    // Under the lock, before anything changes: an answer a thread kept
    // ([`Kept`]) is given no more.
    OPENED.fetch_add(1, Ordering::Release);
    // Taken only under `BUFFERS.write()`: never contended.
    let mirror = RADIX_MIRROR.lock().unwrap_or_else(|e| e.into_inner());
    // Even -> odd: lock-free readers of [`RADIX`] go to the table until the
    // guard is let go.
    RADIX.begin_write();
    BuffersMut {
        map: std::mem::ManuallyDrop::new(map),
        mirror: std::mem::ManuallyDrop::new(mirror),
        dropped: Vec::new(),
        _held: larp_tracy::zone!("buffers table: held for a change"),
    }
}

// ---- `LARP_SHADOW_RADIX` ----
//
// Adapted from larp-more-better v0.7.0 (commit 862f596,
// `crates/larp-gpu/src/shadow.rs` `BufferTable` / `RADIX` / `RADIX_TLS`,
// GPL-3.0-or-later).
//
// [`RADIX`] mirrors every entry of [`BUFFERS`] in a lock-free 2-level 64 KiB
// page table (`< 1 TiB` title VAs). Every change to the table goes through
// [`buffers_mut`], whose guard ([`BuffersMut`]) moves the radix epoch even ->
// odd under the lock and back on drop, and each change of an entry's key set
// or copy is mirrored there ([`BuffersMut::radix_reindex`],
// [`BuffersMut::radix_shadow`]). A recording thread answers a materialized
// plain or in-class asks with no lock and no O(buffers) snapshot rebuild
// (unlike `LARP_SHADOW_RCU`, kept as the next fallback); anything the radix
// cannot answer (fed heap, no copy made, overflow, a writer in flight) falls
// through to the RCU snapshot and then [`lookup`] unchanged.

/// The lock-free mirror of [`BUFFERS`].
pub(super) static RADIX: radix::BufferRadix<Shadow> = radix::BufferRadix::new();

thread_local! {
    /// Per-thread `Weak<Shadow>` slot and split cache for [`RADIX`].
    pub(super) static RADIX_TLS: std::cell::RefCell<radix::TlsCache<Shadow>> =
        const { std::cell::RefCell::new(radix::TlsCache::new()) };
}

/// The writer side of [`RADIX`]: its slot allocators and each entry's
/// handle. Locked only inside [`buffers_mut`] (under `BUFFERS.write()`).
pub(super) struct RadixMirror {
    pub(super) writer: radix::RadixWriter,
    pub(super) handles: BTreeMap<(u64, usize), radix::RadixHandle>,
}

pub(super) static RADIX_MIRROR: Mutex<RadixMirror> =
    Mutex::new(RadixMirror { writer: radix::RadixWriter::new(), handles: BTreeMap::new() });

/// `LARP_SHADOW_RADIX` (default on; `0`, `off`, `false` or `no` turns it
/// off, leaving the radix unmaintained and unread).
pub(super) fn shadow_radix_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = shadow_rcu_from(std::env::var("LARP_SHADOW_RADIX").ok().as_deref());
        tracing::info!(on, "shadow: lock-free radix page table lookups (LARP_SHADOW_RADIX)");
        on
    })
}

/// Diagnostics: asks answered by [`RADIX`] (a shared count every recording
/// thread writes: not kept in a release build).
#[cfg(feature = "diagnostics")]
pub(crate) static SHADOW_RADIX_HITS: AtomicU64 = AtomicU64::new(0);

/// The table opened for a change ([`buffers_mut`]): the map, with [`RADIX`]
/// odd until it is let go.
pub(super) struct BuffersMut {
    pub(super) map: std::mem::ManuallyDrop<std::sync::RwLockWriteGuard<'static, Buffers>>,
    pub(super) mirror: std::mem::ManuallyDrop<std::sync::MutexGuard<'static, RadixMirror>>,
    /// The radix's counts on copies it let go: dropped with both locks let go.
    pub(super) dropped: Vec<Arc<Shadow>>,
    /// Diagnostics (`LARP_SLOW_ZONES`): how long the table was held.
    pub(super) _held: larp_tracy::Zone,
}

impl std::ops::Deref for BuffersMut {
    type Target = Buffers;

    #[inline]
    fn deref(&self) -> &Buffers {
        &self.map
    }
}

impl std::ops::DerefMut for BuffersMut {
    #[inline]
    fn deref_mut(&mut self) -> &mut Buffers {
        &mut self.map
    }
}

impl BuffersMut {
    /// Whether the fast path must leave the copy to [`lookup`], which keeps
    /// the fed heap's answer on the thread ([`Kept`]).
    pub(super) fn fed_kept(entry: &Entry) -> bool {
        entry.object.is_none() && entry.shadow.as_ref().is_some_and(|s| s.fed)
    }

    /// `key` was inserted, replaced or removed: [`RADIX`] follows the map.
    pub(super) fn radix_reindex(&mut self, key: (u64, usize)) {
        if !shadow_radix_enabled() {
            return;
        }
        let Self { map, mirror, dropped, .. } = self;
        let mirror: &mut RadixMirror = mirror;
        if let Some(handle) = mirror.handles.remove(&key) {
            dropped.extend(mirror.writer.remove(&RADIX, handle));
        }
        if let Some(entry) = map.get(&key) {
            let handle = mirror.writer.insert(
                &RADIX,
                key.0,
                entry.end,
                key.1,
                entry.object.is_some(),
                entry.shadow.clone(),
                Self::fed_kept(entry),
            );
            mirror.handles.insert(key, handle);
        }
    }

    /// `key`'s copy was made, replaced or let go: [`RADIX`] follows it.
    pub(super) fn radix_shadow(&mut self, key: (u64, usize)) {
        if !shadow_radix_enabled() {
            return;
        }
        let Self { map, mirror, dropped, .. } = self;
        let mirror: &mut RadixMirror = mirror;
        let (Some(entry), Some(handle)) = (map.get(&key), mirror.handles.get_mut(&key)) else {
            // Not mirrored yet (or gone): mirror it as it is.
            self.radix_reindex(key);
            return;
        };
        let fed_kept = Self::fed_kept(entry);
        dropped.extend(match &entry.shadow {
            Some(copy) => mirror.writer.set_shadow(&RADIX, handle, copy.clone(), fed_kept),
            None => mirror.writer.clear_shadow(&RADIX, handle),
        });
    }
}

impl Drop for BuffersMut {
    fn drop(&mut self) {
        // A panic mid-change may leave the radix half updated: its readers
        // go to the table for good. Odd -> even still under the lock.
        if std::thread::panicking() {
            RADIX.mark_poisoned();
        }
        RADIX.end_write();
        // SAFETY: dropped once, here; neither is used again.
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.mirror);
            std::mem::ManuallyDrop::drop(&mut self.map);
        }
        drop(std::mem::take(&mut self.dropped));
    }
}

pub(super) enum RadixOutcome {
    Hit(Arc<Shadow>),
    Miss,
    SlowPath,
}

/// [`RADIX`]'s answer for a plain mirrored copy, an in-class buffer object's,
/// or a guaranteed miss across the quiescent table: `SlowPath` where [`lookup`]
/// must decide.
#[inline]
pub(super) fn shadow_from_radix(address: u64, end: u64) -> RadixOutcome {
    let epoch = RADIX.epoch();
    if epoch & 1 != 0 {
        return RadixOutcome::SlowPath;
    }
    let outcome = RADIX_TLS.with_borrow_mut(|tls| RADIX.lookup_with_tls(tls, epoch, address, end));
    let radix::FastLookup::Hit { copy, has_object } = outcome else {
        return match outcome {
            radix::FastLookup::Miss => RadixOutcome::Miss,
            radix::FastLookup::SlowPath => RadixOutcome::SlowPath,
            radix::FastLookup::Hit { .. } => unreachable!(),
        };
    };
    // A buffer object that left its class: its uploaded copy is replaced
    // by [`lookup`].
    if has_object && copy.uploaded.as_ref().is_some_and(|o| !o.in_class()) {
        return RadixOutcome::SlowPath;
    }
    #[cfg(feature = "diagnostics")]
    SHADOW_RADIX_HITS.fetch_add(1, Ordering::Relaxed);
    RadixOutcome::Hit(copy)
}

/// How often the table of title buffers was opened for a change
/// ([`buffers_mut`]).
pub(super) static OPENED: AtomicU64 = AtomicU64::new(0);

// ---- `LARP_SHADOW_RCU` ----
//
// Adapted from larp-more-better v0.6.3 (`crates/larp-gpu/src/shadow.rs`,
// `BufferIndex` / `shadow_from_index`, GPL-3.0-or-later).
//
// An immutable, sorted snapshot of [`BUFFERS`] published per table epoch
// ([`OPENED`]): a recording thread answers a plain mirrored ask from its own
// `Arc` of the snapshot with no lock taken, instead of sharing the table's
// read lock with every other recording thread (and queueing behind each
// writer of [`buffers_mut`]). Any change to the table bumps the epoch first,
// so a snapshot of an older epoch is never consulted; an ask the snapshot
// cannot answer (fed heap, buffer objects, no copy made yet, no holder)
// falls through to [`lookup`] unchanged.

/// A sorted snapshot that preserves the reverse BTree walk of
/// [`holding_entry`], including duplicate starts and unmaterialized buffers
/// that mask older overlapping copies.
pub(super) struct BufferIndex<T> {
    pub(super) epoch: u64,
    pub(super) entries: Vec<(u64, u64, T)>,
}

impl<T> BufferIndex<T> {
    /// The value of the buffer that holds `[start, end)`, as
    /// [`holding_entry`] would pick it.
    pub(super) fn holding(&self, start: u64, end: u64) -> Option<&T> {
        let count = self.entries.partition_point(|&(from, ..)| from <= start);
        self.entries[..count].iter().rev().take(64).find(|(_, to, _)| *to >= end).map(|(_, _, value)| value)
    }
}

/// An idle recorder can keep the index but cannot pin the copies it indexes.
pub(super) type ShadowIndex = BufferIndex<Option<std::sync::Weak<Shadow>>>;

/// The newest published snapshot.
pub(super) static SHADOW_INDEX: Mutex<Option<Arc<ShadowIndex>>> = Mutex::new(None);

/// Asks that found the published snapshot stale since it was last built:
/// a rebuild (O(buffers) under the table's read lock) waits until this many
/// asks have paid for it ([`rcu_rebuild_due`]), so a table that changes at
/// every ask (an ADS zoom's bursts of buffer creation) never rebuilds more
/// than a constant factor of the lookups it replaces.
pub(super) static SHADOW_INDEX_STALE: AtomicU64 = AtomicU64::new(0);
/// Snapshots built since the start.
pub(crate) static SHADOW_INDEX_BUILDS: AtomicU64 = AtomicU64::new(0);
/// Diagnostics: asks answered from a snapshot (a shared count every
/// recording thread writes: not kept in a release build).
#[cfg(feature = "diagnostics")]
pub(crate) static SHADOW_INDEX_HITS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    pub(super) static LOCAL_SHADOW_INDEX: std::cell::RefCell<Option<Arc<ShadowIndex>>> =
        const { std::cell::RefCell::new(None) };
}

/// `LARP_SHADOW_RCU` (default on; `0`, `off`, `false` or `no` turns it off).
pub(super) fn shadow_rcu_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = shadow_rcu_from(std::env::var("LARP_SHADOW_RCU").ok().as_deref());
        tracing::info!(on, "shadow: lock-free snapshot lookups (LARP_SHADOW_RCU)");
        on
    })
}

pub(super) fn shadow_rcu_from(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether a stale snapshot of `len` entries is worth rebuilding after
/// `stale` asks found it stale.
pub(super) fn rcu_rebuild_due(stale: u64, len: usize) -> bool {
    stale >= (len as u64 / 8).min(4096)
}

/// The copy of the buffer holding `[start, end)` from the snapshot of the
/// table's current epoch, or `None` where the snapshot has no answer (the
/// caller then asks [`lookup`]).
pub(super) fn shadow_from_index(start: u64, end: u64) -> Option<Arc<Shadow>> {
    LOCAL_SHADOW_INDEX.with_borrow_mut(|local| {
        let opened = OPENED.load(Ordering::Acquire);
        if local.as_ref().is_none_or(|index| index.epoch != opened) {
            let mut published = SHADOW_INDEX.try_lock().ok()?;
            if published.as_ref().is_none_or(|index| index.epoch != opened) {
                let len = published.as_ref().map_or(0, |index| index.entries.len());
                if !rcu_rebuild_due(SHADOW_INDEX_STALE.fetch_add(1, Ordering::Relaxed), len) {
                    return None;
                }
                let map = buffers();
                // Under the read lock no writer is in [`buffers_mut`]: the
                // epoch read here is the one the snapshot shows.
                let index = BufferIndex {
                    epoch: OPENED.load(Ordering::Acquire),
                    entries: map
                        .iter()
                        .map(|(&(from, _), entry)| {
                            // The fed heap keeps its own answer ([`Kept`]) in
                            // lookup; buffer objects are checked there for a
                            // change of class.
                            let copy = entry
                                .shadow
                                .as_ref()
                                .filter(|s| entry.object.is_none() && !s.fed)
                                .map(Arc::downgrade);
                            (from, entry.end, copy)
                        })
                        .collect(),
                };
                drop(map);
                SHADOW_INDEX_STALE.store(0, Ordering::Relaxed);
                SHADOW_INDEX_BUILDS.fetch_add(1, Ordering::Relaxed);
                let old = published.replace(Arc::new(index));
                *local = published.clone();
                drop(published);
                drop(old);
            } else {
                *local = published.clone();
            }
        }
        let index = local.as_ref()?;
        if index.epoch != opened {
            return None;
        }
        let copy = index.holding(start, end)?.as_ref()?.upgrade()?;
        #[cfg(feature = "diagnostics")]
        SHADOW_INDEX_HITS.fetch_add(1, Ordering::Relaxed);
        Some(copy)
    })
}

/// An answer of [`lookup`] a thread keeps: while the table is as it was
/// (`opened`), every ask `[address, end)` with `from <= address < until` and
/// `end <= self.end` finds the same buffer, whose copy is `copy`, the fed
/// heap's.
///
/// The answer holds the copy (`copy`, counted on this thread alone): an ask
/// it answers takes a count of the thread's and writes nothing another
/// thread reads ([`Found`]). A copy the table has let go stays with the
/// thread until its next ask no answer meets ([`found`]): at most [`KEPT`]
/// copies, with a thread that asks no more.
///
/// Why the span answers alike ([`holding_span`]): the buffer that holds an
/// ask is the first, going down from the ask's address among the buffers
/// that start at or below it, that ends at or past the ask's end. From
/// `from` to `until` the buffers that start at or below the address are the
/// same ones in the same order, and those passed over before the holder end
/// at or below `from`, so they hold no ask that begins there.
pub(super) struct Kept {
    pub(super) opened: u64,
    pub(super) from: u64,
    pub(super) until: u64,
    pub(super) end: u64,
    pub(super) copy: std::rc::Rc<Arc<Shadow>>,
}

/// A copy [`found`] gives. One a thread's kept answer gives ([`Kept`]) is
/// counted on that thread alone: taking it and letting it go write nothing
/// the other recording threads read, where a count on the copy itself is
/// one line of memory all of them write at every view made and every
/// address looked up. [`Found::shared`] takes the copy's own count, for
/// what outlives the ask or leaves the thread. One that stays for the run
/// ([`crate::pieces::staying`]) is only lent: nothing is counted.
pub(crate) enum Found {
    Kept(std::rc::Rc<Arc<Shadow>>),
    Shared(Arc<Shadow>),
    Stays(&'static Arc<Shadow>),
}

impl std::ops::Deref for Found {
    type Target = Arc<Shadow>;

    fn deref(&self) -> &Arc<Shadow> {
        match self {
            Found::Kept(copy) => copy,
            Found::Shared(copy) => copy,
            Found::Stays(copy) => copy,
        }
    }
}

impl Found {
    /// The copy, counted on itself.
    pub(crate) fn shared(self) -> Arc<Shadow> {
        match self {
            Found::Kept(copy) => Arc::clone(&copy),
            Found::Shared(copy) => copy,
            Found::Stays(copy) => Arc::clone(copy),
        }
    }
}

/// Answers a thread keeps at a time. 32 (was 16; larp-more-better v0.6.3,
/// GPL-3.0-or-later, keeps 32 per thread): a subrender worker in a dense
/// gunfight touches more distinct title buffers between two table changes
/// than 16 answers hold, and every miss takes the table's shared lock.
pub(super) const KEPT: usize = 32;

thread_local! {
    /// The thread's kept answers and the place of the next one.
    pub(super) static KEPT_ANSWERS: std::cell::RefCell<(Vec<Kept>, usize)> = const { std::cell::RefCell::new((Vec::new(), 0)) };
}

/// Asks for the fed heap answered by a kept answer, and by the table
/// (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(super) static KEPT_ASKS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// [`OPENED`] at the last report.
#[cfg(feature = "diagnostics")]
pub(super) static OPENED_SEEN: AtomicU64 = AtomicU64::new(0);

/// The diagnostics report's line of [`KEPT_ASKS`] and [`LOST`].
#[cfg(feature = "diagnostics")]
pub(crate) fn kept_report(frames: f64) {
    let n = |k: usize| KEPT_ASKS[k].swap(0, Ordering::Relaxed) as f64 / frames;
    let opened = OPENED.load(Ordering::Relaxed);
    tracing::debug!(
        "the fed heap's copy found by address per frame: {:.0} by an answer the thread kept, {:.0} by the table \
         of title buffers; the table opened for a change {:.1} times a frame; copies made and let go, another \
         thread's stored first or the buffer changed, {:.2} a frame",
        n(0),
        n(1),
        opened.abs_diff(OPENED_SEEN.swap(opened, Ordering::Relaxed)) as f64 / frames,
        LOST.swap(0, Ordering::Relaxed) as f64 / frames
    );
}

/// `f` of the copy a kept answer of the calling thread gives for `[address,
/// end)`, if one does. Checks `kept.is_empty()` before loading `OPENED` so
/// threads without fed-heap entries never touch the shared generation line.
#[inline]
pub(super) fn kept<R>(address: u64, end: u64, f: impl FnOnce(&Kept) -> R) -> Option<R> {
    KEPT_ANSWERS.with_borrow_mut(|(kept, _)| {
        // keep() retains only one generation. Retire it on this probe so
        // radix hits and misses need no second trip through TLS.
        if kept.first()?.opened != OPENED.load(Ordering::Acquire) {
            kept.clear();
            return None;
        }
        kept.iter()
            .find(|k| k.from <= address && address < k.until && end <= k.end)
            .map(f)
    })
}

/// The calling thread keeps `answer`, and lets go the answers the table's
/// change has ended, with their copies; with none ended and no place free,
/// in the place of the oldest.
pub(super) fn keep(answer: Kept) {
    KEPT_ANSWERS.with_borrow_mut(|(kept, next)| {
        kept.retain(|k| k.opened == answer.opened);
        keep_in_ring(kept, next, KEPT, answer);
    });
}

/// Puts `item` in `ring` (at most `most` items): in a free place, else in the
/// place of the oldest (`next`, the place to take next).
pub(super) fn keep_in_ring<T>(ring: &mut Vec<T>, next: &mut usize, most: usize, item: T) {
    if ring.len() < most {
        ring.push(item);
    } else {
        *next %= most;
        ring[*next] = item;
        *next = (*next + 1) % most;
    }
}

#[cfg(test)]
pub(super) mod kept_ring_tests {
    use super::{KEPT, keep_in_ring};

    #[test]
    fn a_thread_keeps_thirty_two_answers_and_replaces_the_oldest() {
        assert_eq!(KEPT, 32);
        let (mut ring, mut next) = (Vec::new(), 0);
        for i in 0..KEPT {
            keep_in_ring(&mut ring, &mut next, KEPT, i);
        }
        assert_eq!(ring, (0..KEPT).collect::<Vec<_>>(), "all 32 kept, none replaced");
        for i in KEPT..KEPT + 3 {
            keep_in_ring(&mut ring, &mut next, KEPT, i);
        }
        assert_eq!(ring.len(), KEPT);
        assert_eq!(&ring[..4], &[KEPT, KEPT + 1, KEPT + 2, 3], "the oldest three replaced in order");
        // A ring cut short by a table change keeps filling before replacing.
        ring.truncate(5);
        keep_in_ring(&mut ring, &mut next, KEPT, 99);
        assert_eq!((ring.len(), ring[5]), (6, 99));
    }
}

/// How the layer registers a title buffer (`crate::wcheap::registering`).
pub(crate) enum Registered {
    /// Mirrored, as any title memory.
    Mirrored,
    /// A buffer of the write-combined heap the GPU owns (`crate::wcheap`):
    /// with whether it has bytes the CPU wrote (initial data).
    Taken(bool),
    /// A buffer object of `crate::bufobj`.
    Uploaded(Arc<crate::bufobj::Object>),
}

/// A title buffer exists at `start` (`len` bytes). Inside the title's
/// creation of a buffer the write-combined heap gives to the GPU
/// (`crate::wcheap::registering`), it is taken here, before anything can
/// ask for its copy: a copy of another title buffer still registered over
/// its bytes (the buffer that had the address before, kept past its
/// release) is let go first, and windows outside buffers already over it
/// are counted (`crate::regions::Refused::WindowBefore`). Inside the
/// creation of a buffer object of `crate::bufobj` this registration is the
/// object's, and other title buffers still registered over its bytes are
/// let go the same way.
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let class = crate::wcheap::registering(start as usize, len as usize);
    insert(resource, start, len, class);
}

/// The buffer object `object` (`crate::bufobj`), which no resource of the
/// API registered inside its creation, at the creation's return: with
/// count x stride, under no resource (key 0).
pub(crate) fn register_object(object: Arc<crate::bufobj::Object>) {
    let (start, len) = (object.start as u64, object.len as u64);
    insert(0, start, len, Registered::Uploaded(object));
}

/// Whether a registered title buffer shares a byte with `[start, start +
/// len)`.
pub(crate) fn meets_registered(start: usize, len: usize) -> bool {
    let (start, end) = (start as u64, (start + len.max(1)) as u64);
    buffers().range(..(end, 0)).rev().take(256).any(|(_, e)| e.end > start)
}

pub(super) fn insert(resource: usize, start: u64, len: u64, class: Registered) {
    let end = start + len;
    let take = match class {
        Registered::Taken(data) => Some(data),
        _ => None,
    };
    let uploaded = matches!(class, Registered::Uploaded(_));
    let mut stale: Vec<Arc<Shadow>> = Vec::new();
    // The end of an entry this one replaces under the same key, if longer:
    // its range is told changed too.
    let mut told = end;
    {
        let mut map = buffers_mut();
        // Another buffer registered over a buffer object in its class: its
        // entry is not the object's (counted, must be 0).
        if !uploaded
            && crate::bufobj::any()
            && map
                .range(..(end, 0))
                .rev()
                .take(256)
                .any(|(_, e)| e.end > start && e.object.as_ref().is_some_and(|o| o.in_class()))
        {
            crate::bufobj::registered_over(start as usize, len as usize);
        }
        if take.is_some() || uploaded {
            let over: Vec<(u64, usize)> = map
                .range(..(end, 0))
                .rev()
                .take(256)
                .filter(|(k, e)| e.end > start && (k.1 != resource || uploaded))
                .map(|(k, _)| *k)
                .collect();
            for key in over {
                let gone = map.remove(&key);
                map.radix_reindex(key);
                if let Some(entry) = &gone {
                    crate::descriptor::stage::changed(key.0, entry.end);
                }
                let gone = gone.and_then(|e| e.shadow);
                if take.is_some() {
                    crate::wcheap::stale_entry(gone.is_some());
                }
                stale.extend(gone);
            }
        }
        let (taken, upload, object) = match class {
            Registered::Mirrored => (false, false, None),
            Registered::Taken(data) => (true, data, None),
            Registered::Uploaded(object) => (false, false, Some(object)),
        };
        insert_entry(
            &mut map,
            (start, resource),
            Entry { end, shadow: None, taken, upload, object },
            &mut told,
            &mut stale,
        );
        map.radix_reindex((start, resource));
        // The buffer answers for its range from now on (and the one it
        // replaced no more for its own). Told under the lock, as every
        // other change is: no find sees the new map with the old count.
        crate::descriptor::stage::changed(start, told);
    }
    for shadow in stale {
        crate::host::retire(shadow);
    }
    if take.is_some() {
        let (windows, any_removable) = {
            let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
            let mut count = 0usize;
            let mut removable = false;
            for (_, s) in overlapping_windows(&loose, start, end, &LONGEST_WINDOW) {
                count += 1;
                removable |= s.window && !s.owned;
            }
            (count, removable)
        };
        for _ in 0..windows {
            crate::regions::refused(crate::regions::Refused::WindowBefore, start as usize, len as usize);
        }
        // Loose title mirrors over the new taken buffer would keep serving
        // (and refreshing) stale title bytes: retire the map's non-owned
        // windows over it so later asks make clipped windows instead
        // (issue #266). Held copies age out through `let_go_idle`.
        // `regions::take` already ran before this `LOOSE.read()` scan, and
        // `loose_window` rechecks `regions::touches_taken` under `LOOSE.write()`,
        // so when the read scan sees no removable window none can be published
        // over `[start, end)` afterward.
        if any_removable {
            let gone: Vec<Arc<Shadow>> = {
                let mut loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
                let over: Vec<(u64, u64)> = overlapping_windows(&loose, start, end, &LONGEST_WINDOW)
                    .filter(|(_, s)| s.window && !s.owned)
                    .map(|(k, _)| *k)
                    .collect();
                over.into_iter().filter_map(|key| loose.remove(&key)).collect()
            };
            for shadow in gone {
                let (wstart, wlen) = shadow.span();
                crate::descriptor::stage::changed(wstart, wstart + wlen);
                crate::host::retire(shadow);
            }
        }
    }
}

/// The buffer object `object` (`crate::bufobj`) is released, or another
/// creation took its memory: its entries go, however they were registered,
/// with their copies, which the lists and uploads that hold them keep
/// alive.
pub(crate) fn let_go_object(object: &Arc<crate::bufobj::Object>) {
    let start = object.start as u64;
    let gone: Vec<Arc<Shadow>> = {
        let mut map = buffers_mut();
        let keys: Vec<(u64, usize)> = map
            .range((start, 0)..=(start, usize::MAX))
            .filter(|(_, e)| e.object.as_ref().is_some_and(|o| Arc::ptr_eq(o, object)))
            .map(|(k, _)| *k)
            .collect();
        let mut gone = Vec::new();
        for k in keys {
            let Some(e) = map.remove(&k) else { continue };
            map.radix_reindex(k);
            crate::descriptor::stage::changed(start, e.end);
            gone.extend(e.shadow);
        }
        gone
    };
    for shadow in gone {
        crate::host::retire(shadow);
    }
}

/// A write lock on the buffer object `object` (`crate::bufobj`) closed:
/// the whole object goes up from title memory to its copy, ordered before
/// the next submission ([`owned_sends`]); before its first use nothing
/// does (that use reads title memory).
pub(crate) fn object_written(object: &Arc<crate::bufobj::Object>) -> crate::bufobj::Closed {
    let start = object.start as u64;
    // Only a positive identity match answers a close. Reuse of the same
    // VA, overlapping registrations and class changes need the table walk.
    if shadow_radix_enabled()
        && let RadixOutcome::Hit(copy) = shadow_from_radix(start, start + object.len as u64)
        && copy.uploaded.as_ref().is_some_and(|o| Arc::ptr_eq(o, object))
    {
        owned_upload(&copy, Upload::Written);
        return crate::bufobj::Closed::Sent;
    }
    let shadow = {
        let map = buffers();
        map.range((start, 0)..=(start, usize::MAX))
            .find(|(_, e)| e.object.as_ref().is_some_and(|o| Arc::ptr_eq(o, object)))
            .and_then(|(_, e)| e.shadow.clone())
            .filter(|s| s.uploaded.is_some())
    };
    match shadow {
        Some(shadow) => {
            owned_upload(&shadow, Upload::Written);
            crate::bufobj::Closed::Sent
        }
        None => crate::bufobj::Closed::BeforeUse,
    }
}

/// The taken buffer at `start` (`crate::wcheap`) closed a write lock: the
/// whole buffer goes up from title memory to its copy, ordered before the
/// next submission ([`owned_sends`]), or when the copy is made if it is not
/// yet. Some(true) if it went up now, Some(false) if it waits for the copy,
/// None if no taken buffer is registered there.
pub(crate) fn taken_written(start: u64) -> Option<bool> {
    // Its copy made, as at most closes: found with the table left as it is.
    let made = buffers()
        .range((start, 0)..=(start, usize::MAX))
        .map(|(_, e)| e)
        .find(|e| e.taken)
        .and_then(|e| e.shadow.clone().filter(|s| s.taken));
    if let Some(shadow) = made {
        owned_upload(&shadow, Upload::Written);
        return Some(true);
    }
    let shadow = {
        let mut map = buffers_mut();
        let entry = map.range_mut((start, 0)..=(start, usize::MAX)).map(|(_, e)| e).find(|e| e.taken)?;
        match &entry.shadow {
            Some(shadow) if shadow.taken => shadow.clone(),
            _ => {
                entry.upload = true;
                let len = entry.end - start;
                drop(map);
                // Start with the small taken buffers. Large initial uploads
                // are best left to their first real consumer.
                if len <= crate::directslab::MAX_SLICE {
                    crate::bufahead::taken_missing(start, len);
                }
                return Some(false);
            }
        }
    };
    owned_upload(&shadow, Upload::Written);
    Some(true)
}

/// The readback object at `start` (`crate::copyback`) holds a CPU write
/// found at a lock's close: the whole object goes up from title memory to
/// its copy ahead of the next submission, or when the copy is made if it is
/// not yet. True if it went up now.
pub(crate) fn readback_written(start: u64) -> bool {
    // Already materialized in the common case: avoid taking `BUFFERS.write()`
    // and bumping `OPENED` (matching `taken_written`).
    let made = buffers()
        .range((start, 0)..=(start, usize::MAX))
        .map(|(_, e)| e)
        .find(|e| e.taken)
        .and_then(|e| e.shadow.clone().filter(|s| s.readback.is_some()));
    if let Some(shadow) = made {
        owned_upload(&shadow, Upload::Readback);
        return true;
    }
    let shadow = {
        let mut map = buffers_mut();
        let Some(entry) = map.range_mut((start, 0)..=(start, usize::MAX)).map(|(_, e)| e).find(|e| e.taken) else {
            return false;
        };
        match &entry.shadow {
            Some(shadow) if shadow.readback.is_some() => shadow.clone(),
            _ => {
                entry.upload = true;
                return false;
            }
        }
    };
    owned_upload(&shadow, Upload::Readback);
    true
}
