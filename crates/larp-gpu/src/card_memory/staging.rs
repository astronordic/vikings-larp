//! Upload memory for bytes the CPU sends to buffers in the card's memory.
//! A user cuts a piece of `n` bytes, writes the bytes into it, and queues a
//! copy out of it; the submission that takes the copy marks the piece taken
//! by its number. Pieces append to unused bytes of [`ARENA`]-byte arenas.
//! An arena rewinds only once nothing waits in it and the highest submission
//! that took a piece of it has finished. A piece of more than
//! [`ARENA_PIECE_MOST`] bytes is an upload buffer of its own, which the
//! caller retires once its copy is on a queue. A smaller piece can also
//! get its own buffer if a full arena cannot be allocated.
//!
//! Each user keeps its own [`Staging`] behind its own lock (the buffer
//! objects' uploads, `crate::shadow`; the fed heap, `crate::heapfeed`): the
//! arenas are written only under it.
//!
//! The lock protects the arenas; the host's call that makes upload memory is
//! made with no lock held, since the submitting thread waits for the users'
//! locks. So [`Staging::cut`] never makes memory: where no arena has room
//! and none is free, or the piece is a buffer of its own, it says what is
//! wanted ([`Want`]). The user lets its lock go, has it made
//! ([`Want::make`]), takes the lock again and cuts the piece from what was
//! made ([`Staging::cut_with`]). If another thread supplied an arena
//! meanwhile, the extra one is a spare until reused or trimmed.
//!
//! What the users keep for it: a piece's bytes are read and its copy queued
//! in one section of the user's lock, the cut included, so that a later
//! copy holds later bytes whichever threads make them.

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::host;

/// Bytes of an upload arena.
const ARENA: u64 = 16 << 20;
/// An upload of more than this gets a buffer of its own.
const ARENA_PIECE_MOST: u64 = 4 << 20;
/// Maximum number of idle spare arenas retained per [`Staging`] after each sweep (#1403).
const MAX_IDLE_ARENAS: usize = 4;
const IDLE_MS: u64 = 5_000;
/// Give the last arena a longer grace period between bursts, matching
/// the ten seconds used for an idle upload heap under RAM pressure.
/// The idle current arena and the retry of a refused arena at the exact size
/// are adapted from Vodka Continued 0e10bed0 (Ibn-batutta, GPL-3.0-or-later).
const CURRENT_IDLE_MS: u64 = 10_000;

/// `LARP_UPLOAD_IDLE_CURRENT` (default on; `0` or `off` turns it off): whether
/// an idle current arena goes too while the PC is short of memory.
fn current_expires() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_UPLOAD_IDLE_CURRENT", "idle upload arenas go while the PC is short of memory")
}

/// Upload memory cut for one upload: the CPU writes the piece, and the
/// copy of the submission that takes it reads it.
pub(crate) struct Piece {
    pub(crate) buffer: ID3D12Resource,
    /// Where the piece begins in `buffer`.
    pub(crate) offset: u64,
    /// Where the CPU writes it (`buffer`'s mapping at `offset`).
    pub(crate) data: *mut u8,
    /// The arena it was cut from; none for a buffer of its own.
    pub(crate) arena: Option<usize>,
}

/// One arena of upload memory.
struct Arena<B = ID3D12Resource> {
    buffer: B,
    data: *mut u8,
    /// Bytes cut since it was last (re)started.
    used: u64,
    usage: Usage,
}

impl<B> Arena<B> {
    fn append(&mut self, piece: u64) -> u64 {
        let at = self.used;
        debug_assert!(at + piece <= ARENA);
        self.used += piece;
        self.usage.waiting += 1;
        self.usage.idle_since = None;
        at
    }
}

#[derive(Default)]
struct Usage {
    /// Pieces cut and not yet taken by a submission.
    waiting: u32,
    /// The highest submission that took a piece of it: it can rewind
    /// once that one has finished and nothing waits in it.
    sent_in: u64,
    idle_since: Option<u64>,
}

impl Usage {
    fn reusable(&self, finished: u64) -> bool {
        self.waiting == 0 && self.sent_in <= finished
    }

    fn expired(&mut self, finished: u64, now: u64, idle_ms: u64) -> bool {
        self.reusable(finished)
            && now.saturating_sub(*self.idle_since.get_or_insert(now)) >= idle_ms
    }
}

/// A user's arenas.
pub(crate) struct Staging<B = ID3D12Resource> {
    // Keep indices stable while queued pieces still refer to them.
    arenas: Vec<Option<Arena<B>>>,
    /// The arena pieces are cut from now.
    current: Option<usize>,
    /// After two small dedicated uploads, probe once per eight misses.
    small_dedicated: u8,
    /// The name its arenas are given on the host.
    name: &'static str,
    /// Told of every upload buffer made: whether an arena, and its bytes.
    made: fn(bool, u64),
}

// SAFETY: the arenas' mappings are written only by the holder of the
// `Staging` (each user keeps it behind its own lock); D3D12 objects are
// free-threaded.
unsafe impl<B: Send> Send for Staging<B> {}

impl<B> Staging<B> {
    /// Adapted from @frizzynero's Whiskey v0.1.1. When the current arena
    /// fills, prefer the tightest unused tail over restarting a free arena.
    /// A waiting or in-flight prefix is never rewound, even for an exact fit.
    fn next_arena(&mut self, piece: u64, finished: u64, tails: bool) -> Option<usize> {
        // Remember the first reusable arena during the tail search.
        // A miss should not scan the whole table twice under the upload lock.
        let mut free = None;
        let mut best = None;
        for (i, slot) in self.arenas.iter().enumerate() {
            let Some(a) = slot else { continue };
            if a.usage.reusable(finished) {
                free.get_or_insert(i);
                if !tails {
                    break;
                }
            } else if tails && a.used + piece <= ARENA && best.is_none_or(|(_, used)| a.used >= used) {
                best = Some((i, a.used));
            }
        }
        if let Some((i, _)) = best {
            return Some(i);
        }
        let i = free?;
        self.arenas[i].as_mut().unwrap().used = 0;
        Some(i)
    }

    fn has_room(&self, piece: u64) -> bool {
        self.current.is_some_and(|i| self.arenas[i].as_ref().unwrap().used + piece <= ARENA)
    }

    /// Select backing for the aligned cut. Keep the original length for
    /// a dedicated allocation if an arena cannot be made.
    fn prepare_cut(&mut self, len: u64) -> Result<u64, Want> {
        let (name, made) = (self.name, self.made);
        let want = |own| Want { len, own, name, made };
        if len > ARENA_PIECE_MOST {
            return Err(want(true));
        }
        let piece = len.max(1).next_multiple_of(16);
        if !self.has_room(piece) {
            static TAILS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let tails = *TAILS
                .get_or_init(|| std::env::var_os("LARP_UPLOAD_TAILS").is_some_and(|v| v == "1"));
            let Some(i) = self.next_arena(piece, crate::host::finished(), tails) else {
                // Reuse and busy tails still win. A single refusal may be
                // transient, so only back off after a second one.
                return Err(want(self.small_dedicated >= 2));
            };
            self.current = Some(i);
        }
        Ok(piece)
    }

    fn accepted_dedicated(&mut self, bytes: u64) {
        // A larger request always needed its own buffer. It says nothing
        // about arena availability, even if the caller now cuts less.
        if bytes <= ARENA_PIECE_MOST {
            self.small_dedicated = if self.small_dedicated == 8 { 1 } else { self.small_dedicated + 1 };
        }
    }

    /// Submission `number` takes one piece of `arena`. Only the highest
    /// submission's completion, with no waiting pieces, permits a rewind.
    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        if let Some(i) = arena {
            let usage = &mut self.arenas[i].as_mut().unwrap().usage;
            usage.waiting = usage.waiting.saturating_sub(1);
            usage.sent_in = usage.sent_in.max(number);
        }
    }

    /// Takes spare arenas beyond [`MAX_IDLE_ARENAS`] or unused for [`IDLE_MS`].
    /// Under RAM pressure the current arena can expire after [`CURRENT_IDLE_MS`].
    /// Drop the returned buffers outside the lock.
    pub(crate) fn trim(&mut self, finished: u64, now: u64) -> Vec<B> {
        self.trim_idle(finished, now, crate::heaps::low_ram() && current_expires())
    }

    fn trim_idle(&mut self, finished: u64, now: u64, low_ram: bool) -> Vec<B> {
        let mut idle = 0usize;
        let mut released = Vec::new();
        for (i, slot) in self.arenas.iter_mut().enumerate() {
            let Some(arena) = slot.as_mut() else {
                continue;
            };
            if self.current == Some(i) {
                // Keep the last arena warm through short pauses. The spare
                // count alone must never evict it.
                if !low_ram {
                    arena.usage.idle_since = None;
                    continue;
                }
                if !arena.usage.expired(finished, now, CURRENT_IDLE_MS) {
                    continue;
                }
                self.current = None;
            } else if !arena.usage.reusable(finished) {
                continue;
            } else if idle < MAX_IDLE_ARENAS && !arena.usage.expired(finished, now, IDLE_MS) {
                idle += 1;
                continue;
            }
            released.push(slot.take().unwrap().buffer);
        }
        while self.arenas.last().is_some_and(Option::is_none) {
            self.arenas.pop();
        }
        if self.arenas.is_empty() && self.arenas.capacity() > MAX_IDLE_ARENAS {
            self.arenas.shrink_to_fit();
        }
        released
    }
}

impl Staging {
    /// No arenas yet. `name`: what its arenas are called on the host;
    /// `made`: told of each upload buffer made (whether an arena, bytes).
    pub(crate) const fn new(name: &'static str, made: fn(bool, u64)) -> Staging {
        Staging { arenas: Vec::new(), current: None, small_dedicated: 0, name, made }
    }

    /// Upload memory for `len` bytes: from an arena, or a buffer of its own
    /// over [`ARENA_PIECE_MOST`]. Makes nothing: where that takes upload
    /// memory not yet made, what is wanted, which the caller makes with its
    /// lock let go and cuts from with [`Staging::cut_with`].
    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        let piece = self.prepare_cut(len)?;
        Ok(self.cut_current(piece))
    }

    /// Upload memory for `len` bytes from `made` (a [`Want`]'s, made with
    /// no lock held): a buffer of its own is the piece; an arena is added
    /// to the arenas, becomes the current one if that has no room for the
    /// piece, and the piece is cut from the current one. `Err(made)`, with
    /// nothing changed, where `made` cannot hold the piece (an arena for a
    /// piece over [`ARENA_PIECE_MOST`], a buffer of its own shorter than
    /// `len`): never for the `len` of the [`Want`] it was made for. The
    /// caller drops it with its lock let go.
    pub(crate) fn cut_with(&mut self, len: u64, made: Made) -> Result<Piece, Made> {
        if made.own {
            if made.len < len {
                return Err(made);
            }
            self.accepted_dedicated(made.len);
            return Ok(Piece { buffer: made.buffer, offset: 0, data: made.data, arena: None });
        }
        if len > ARENA_PIECE_MOST {
            return Err(made);
        }
        self.small_dedicated = 0;
        let arena = Some(Arena { buffer: made.buffer, data: made.data, used: 0, usage: Usage::default() });
        let i = self.arenas.iter().position(Option::is_none).unwrap_or(self.arenas.len());
        if i == self.arenas.len() {
            self.arenas.push(arena);
        } else {
            self.arenas[i] = arena;
        }
        let piece = len.max(1).next_multiple_of(16);
        if !self.has_room(piece) {
            self.current = Some(i);
        }
        Ok(self.cut_current(piece))
    }

    /// [`Staging::cut_with`] of `made` where there is some and it holds the
    /// piece, else [`Staging::cut`]. What of `made` is not used stays in it,
    /// for the caller to drop with its lock let go.
    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        match made.take().map(|m| self.cut_with(len, m)) {
            Some(Ok(piece)) => Ok(piece),
            Some(Err(m)) => {
                *made = Some(m);
                self.cut(len)
            }
            None => self.cut(len),
        }
    }

    /// A piece of `piece` bytes (on 16) from the current arena, which has
    /// room for it.
    fn cut_current(&mut self, piece: u64) -> Piece {
        let i = self.current.expect("an arena with room is current");
        let a = self.arenas[i].as_mut().unwrap();
        let at = a.append(piece);
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Piece { buffer: a.buffer.clone(), offset: at, data: unsafe { a.data.add(at as usize) }, arena: Some(i) }
    }
}

/// Upload memory a [`Staging::cut`] wants made: an arena, or a buffer of
/// its own of `len` bytes.
pub(crate) struct Want {
    len: u64,
    own: bool,
    name: &'static str,
    made: fn(bool, u64),
}

impl Want {
    fn bytes(&self) -> u64 {
        if self.own { self.len } else { ARENA }
    }

    /// Make upload memory outside the staging lock. After trimming, a
    /// small write may fit even when the host refuses a whole new arena.
    pub(crate) fn make(self) -> Option<Made> {
        self.make_with(Self::allocate)
    }

    /// Keep the close-specific allocation fault scoped to close uploads.
    pub(crate) fn make_for_close(self) -> Option<Made> {
        self.make_with(|want| {
            #[cfg(test)]
            if !want.own && crate::shadow::first_upload_tests::refuse_close_arena() {
                return None;
            }
            want.allocate()
        })
    }

    fn make_with<T>(self, mut make: impl FnMut(Self) -> Option<T>) -> Option<T> {
        if self.len > ARENA_PIECE_MOST {
            return make(self);
        }
        // During backoff still try the arena if the exact request fails.
        let retry = Self { own: !self.own, ..self };
        make(self).or_else(|| make(retry))
    }

    fn allocate(self) -> Option<Made> {
        let bytes = self.bytes();
        #[cfg(test)]
        if tests::refuse(bytes) {
            return None;
        }
        let host = host()?;
        let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, bytes)?;
        if !self.own {
            let name = self.name;
            crate::host::name(&buffer, || name.into());
        }
        (self.made)(!self.own, bytes);
        Some(Made { buffer, data, own: self.own, len: bytes })
    }
}

/// Upload memory made for a [`Want`], for [`Staging::cut_with`].
pub(crate) struct Made {
    buffer: ID3D12Resource,
    data: *mut u8,
    own: bool,
    len: u64,
}

#[cfg(test)]
mod tests;
