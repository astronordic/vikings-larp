// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from larp-more-better v0.6.3 (apps/larp/src/vehfree.rs and crates/larp-game/src/hooks.rs).
//! The vehicles' two-layer GPU buffer pool ("standard_vehicle_2lyr_compute",
//! `VehFreeList`): its list walks capped by default.
//!
//! Runs play-20261205-154606 and play-20261206-183355 froze for good: a
//! title job thread walked the pool's free list in `sub_142626830` (first
//! fit) at full CPU for 22 s with the same registers, holding the title
//! lock at title+0x76B8E70, until the title's 30 s watchdog ended the
//! process. The walk's only ways out are "found" and the sentinel, so the
//! free list held a loop that missed the sentinel. Its twin
//! `sub_142626930` (last fit, backward) and the backward walk of the
//! address list in the free path `sub_140AD5100` have the same shape.
//!
//! - `LARP_VEH_FREELIST_GUARD` (on by default; `0` turns it off): the three
//!   functions are detoured. Before
//!   the title's own walk, the same walk is made here, at most once over
//!   each node (the pool's node count, `dword_14908F01C`). If it ends as the
//!   title's would, the title's function runs as it was. If it comes back
//!   to a node, or would read a node past the table, the title's function
//!   is not run: the allocs return 0, the title's own "no room" (their
//!   callers `sub_140BC0530` / `sub_140BC0670` try once more and leave the
//!   vehicle's record without that buffer, `+12` / `+14` zero, which
//!   `sub_140BC0750` and `sub_14082C970` take as "nothing to draw with"),
//!   and the free returns without freeing (its callers ignore its result;
//!   the block stays taken). A warning says so with the loop's nodes, the
//!   first time and then at 2, 4, 8, ... times; the node table and the
//!   pool's globals go to `stalls.log` in `LARP_DATA_DIR` (the run's
//!   `larp-stalls.log`), once a run. The same holds for the links the
//!   title uses at the node its walk stopped on (the block an alloc found,
//!   the next block of a free that merges both neighbours): each must name
//!   a node of the table. And for the free's search for an unused
//!   free-block node: if it would find none and stop on the head (an
//!   `int3` at title+0xAD52AB) or past the table, the free is not run.
//!   The guard also says when an alloc is asked for an owner node that is
//!   still linked (see below): the first 20 times a run with the thread,
//!   the owner's record (`+12`/`+14` sizes, `+24` reference count, `+36`
//!   handle count) and the title's frames on the stack, then their count
//!   at powers of two; a dump of its own the first time.
//! - `LARP_VEH_REALLOC_FREE` (implies the guard; unset, it follows the
//!   guard, so on by default): an alloc for an owner node that is still
//!   linked frees it first (through the guarded free), and returns "no
//!   room" if that free is refused.
//!
//! Why the second switch: `sub_140BC0380` grows a record's block in three
//! steps, each under the lock on its own: an unlocked size check, the free
//! (`sub_140BC04D0`, which does nothing when the record's size word is
//! already 0), then the alloc (`sub_140BC0530`, which zeroes that word and
//! links the owner node in again without asking whether it is still
//! linked). Two job threads on the same record can run them as A free,
//! B free (nothing), A alloc, B alloc: the owner node is then linked twice
//! in the address list. A model of the title's alloc and free (this
//! module's tests) never corrupts the lists without such a double alloc,
//! and with them it reaches free-list loops and endless free walks; with
//! the free-first rule it stays sound. That race is not seen in a run yet:
//! the guard's "still linked" line is what would show it.
//!
//! `vehlock.rs` serializes the three detours, including the walk and the
//! operation it protects. A grow can span multiple detours, so the
//! free-first rule still matters when two grows interleave.
//!
//! Every writer of the lists holds the title lock (title+0x76B8E70) and so
//! do the callers of all three functions, so the walk made here reads the
//! lists as the title's own will. With neither switch on nothing is placed.

use crate::poolfix::image;
use larp_game::hooks::Function;
use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

#[derive(Clone, Copy)]
struct VehFreeList {
    first_fit: Function,
    last_fit: Function,
    free: Function,
    count: usize,
    table: usize,
    first_free: usize,
    head: usize,
    sentinel: usize,
    header: usize,
    header_len: usize,
    records: usize,
    record_count: usize,
}

const TABLE: VehFreeList = VehFreeList {
    first_fit: Function {
        rva: 0x262_6830,
        entry: &[0x56, 0x48, 0x83, 0xEC, 0x20],
        rip_relative: &[],
    },
    last_fit: Function {
        rva: 0x262_6930,
        entry: &[0x56, 0x48, 0x83, 0xEC, 0x20],
        rip_relative: &[],
    },
    free: Function {
        rva: 0xAD_5100,
        entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
        rip_relative: &[],
    },
    count: 0x908_F01C,
    table: 0x908_F020,
    first_free: 0x908_F02E,
    head: 0x908_F030,
    sentinel: 0x908_F032,
    header: 0x908_F018,
    header_len: 0x30,
    records: 0x908_EFF0,
    record_count: 0x908_F040,
};

/// Bytes of one node.
const NODE: usize = 20;
/// A link that names no node.
const NONE: u16 = 0xFFFF;
/// Nodes the log line names, at most.
const NAMED: usize = 16;

/// One node of the table: `{u16 addr_next, u16 addr_prev, u16 free_next,
/// u16 free_prev, u32 offset, u32 size, u16, u16}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Node {
    addr_next: u16,
    addr_prev: u16,
    free_next: u16,
    free_prev: u16,
    offset: u32,
    size: u32,
    tail: u32,
}

impl Node {
    fn read(bytes: &[u8]) -> Self {
        let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        Self {
            addr_next: u16_at(0),
            addr_prev: u16_at(2),
            free_next: u16_at(4),
            free_prev: u16_at(6),
            offset: u32_at(8),
            size: u32_at(12),
            tail: u32_at(16),
        }
    }

    /// Not in either list: what `sub_140AD5100` returns early on (size 0,
    /// every link none), and what an unused node is.
    fn unlinked(&self) -> bool {
        self.size == 0
            && [
                self.addr_next,
                self.addr_prev,
                self.free_next,
                self.free_prev,
            ] == [NONE; 4]
    }

    fn text(&self, index: u16) -> String {
        format!(
            "{index}: offset={} size={} addr={}<>{} free={}<>{}",
            self.offset,
            self.size,
            link(self.addr_prev),
            link(self.addr_next),
            link(self.free_prev),
            link(self.free_next)
        )
    }
}

fn link(at: u16) -> String {
    if at == NONE {
        "-".to_owned()
    } else {
        at.to_string()
    }
}

/// The pool as the title's globals give it, read under its lock.
#[derive(Debug, Clone, Copy)]
struct Pool<'a> {
    nodes: &'a [u8],
    first_free: u16,
    head: u16,
    sentinel: u16,
}

impl Pool<'_> {
    fn count(&self) -> usize {
        self.nodes.len() / NODE
    }

    fn node(&self, at: u16) -> Option<Node> {
        let at = usize::from(at);
        (at < self.count()).then(|| Node::read(&self.nodes[at * NODE..(at + 1) * NODE]))
    }

    fn owner(&self, at: u16) -> Option<Node> {
        self.node(at)
            .filter(|_| at < self.first_free && at != self.head && at != self.sentinel)
    }

    /// A free-block node (`sub_140AD52D0`).
    fn is_free(&self, at: u16) -> bool {
        at >= self.first_free && at != self.head && at != self.sentinel
    }
}

/// What a walk does at a node.
enum Step {
    /// The title's walk ends here.
    Stop,
    /// It goes on to this node.
    Next(u16),
}

/// How a walk the title is about to make would go.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Walk {
    /// It ends (or is not made).
    Ends,
    /// It comes back to a node: `path` from its start, the loop from
    /// `path[from]` on.
    Loops { path: Vec<u16>, from: usize },
    /// It would read node `index` (past the table, or not one a walk may
    /// end on) after `after` (`None`: the first read). Also a link the
    /// title uses at the node its walk stopped on (`after`) that names no
    /// node of the table.
    Off { index: u16, after: Option<u16> },
    /// The free's search for an unused free-block node finds none and stops
    /// on node `at`: the head (the title's `int3` at title+0xAD52AB), the
    /// sentinel, or past the table.
    NoSpare { at: u16 },
}

/// The walk from `start`, as `step` goes at each node, made at most once
/// over each node (no allocation unless it does not end): `Ok` with the
/// node it stops on.
fn walk(pool: &Pool, start: u16, step: impl Fn(&Node) -> Step) -> Result<(u16, Node), Walk> {
    let mut at = start;
    let mut prev = None;
    for _ in 0..=pool.count() {
        let Some(node) = pool.node(at) else {
            return Err(Walk::Off {
                index: at,
                after: prev,
            });
        };
        match step(&node) {
            Step::Stop => return Ok((at, node)),
            Step::Next(next) => {
                prev = Some(at);
                at = next;
            }
        }
    }
    // More steps than nodes: it came back to one. Again, keeping the path.
    let mut seen = vec![usize::MAX; pool.count()];
    let mut path = Vec::new();
    let mut at = start;
    loop {
        let i = usize::from(at);
        if seen[i] != usize::MAX {
            return Err(Walk::Loops {
                from: seen[i],
                path,
            });
        }
        seen[i] = path.len();
        path.push(at);
        match pool.node(at).map(|n| step(&n)) {
            Some(Step::Next(next)) if usize::from(next) < pool.count() => at = next,
            // Not reached: the first walk did not end.
            _ => return Err(Walk::Ends),
        }
    }
}

/// The links the title uses at node `at`, where its walk stopped, each
/// one a node of the table, or the first that is not. The title loads
/// them sign-extended and indexes with their low 32 bits, so 0xFFFF lands
/// about 80 GB past the table.
fn links_in(pool: &Pool, at: u16, links: &[u16]) -> Walk {
    match links.iter().find(|&&l| pool.node(l).is_none()) {
        Some(&index) => Walk::Off {
            index,
            after: Some(at),
        },
        None => Walk::Ends,
    }
}

/// `sub_142626830(owner, size)`'s walk: from the head's `free_next`, the
/// first block of `size` or more, or the sentinel. The loop compares the
/// sign-extended link with the zero-extended sentinel; the first test is
/// of 16 bits. On the block found the title links the owner in before it
/// (the block's `addr_prev`, 0x1426268A5) and, on an exact fit, takes the
/// block out of both lists (its `addr_next`, 0x1426268BF, and its free
/// links in `sub_1426268F0`).
fn first_fit(pool: &Pool, size: u32) -> Walk {
    let Some(head) = pool.node(pool.head) else {
        return Walk::Off {
            index: pool.head,
            after: None,
        };
    };
    if head.free_next == pool.sentinel {
        return Walk::Ends;
    }
    let sentinel = u32::from(pool.sentinel);
    let found = walk(pool, head.free_next, |n| {
        if n.size >= size || n.free_next as i16 as i32 as u32 == sentinel {
            Step::Stop
        } else {
            Step::Next(n.free_next)
        }
    });
    match found {
        Ok((at, n)) if n.size == size => links_in(
            pool,
            at,
            &[n.addr_prev, n.addr_next, n.free_prev, n.free_next],
        ),
        Ok((at, n)) if n.size > size => links_in(pool, at, &[n.addr_prev]),
        Ok(_) => Walk::Ends,
        Err(w) => w,
    }
}

/// `sub_142626930(owner, size)`'s walk: from the sentinel's `free_prev`
/// back to the head, the last block of `size` or more. On the block found
/// the title links the owner in after it (the block's `addr_next`,
/// 0x1426269A3) and, on an exact fit, takes the block out of both lists
/// (its `addr_prev`, 0x1426269B9, and its free links in `sub_1426268F0`).
fn last_fit(pool: &Pool, size: u32) -> Walk {
    let Some(sentinel) = pool.node(pool.sentinel) else {
        return Walk::Off {
            index: pool.sentinel,
            after: None,
        };
    };
    if sentinel.free_prev == pool.head {
        return Walk::Ends;
    }
    let head = u32::from(pool.head);
    let found = walk(pool, sentinel.free_prev, |n| {
        if n.size >= size || n.free_prev as i16 as i32 as u32 == head {
            Step::Stop
        } else {
            Step::Next(n.free_prev)
        }
    });
    match found {
        Ok((at, n)) if n.size == size => links_in(
            pool,
            at,
            &[n.addr_next, n.addr_prev, n.free_prev, n.free_next],
        ),
        Ok((at, n)) if n.size > size => links_in(pool, at, &[n.addr_next]),
        Ok(_) => Walk::Ends,
        Err(w) => w,
    }
}

/// The free-block node `sub_140AD5100` takes for the block it frees when
/// neither neighbour is free: the first of size 0 from the first
/// free-block node on (0x140AD51B0; the search does not skip the head or
/// the sentinel), else where the search ends.
fn spare(pool: &Pool) -> u16 {
    let first = usize::from(pool.first_free);
    (first..pool.count())
        .find(|&i| pool.node(i as u16).is_some_and(|n| n.size == 0))
        .unwrap_or(pool.count().max(first)) as u16
}

/// `sub_140AD5100(owner)`'s walk: none if the node is not linked or an
/// address neighbour is a free block (it merges instead; with both free,
/// the second merge, `sub_140AD52F0` at 0x140AD532D, takes the next
/// block's `addr_next` and `free_next`); else an unused free-block node
/// for the block ([`spare`]), then a walk from its `addr_prev` back past
/// owner nodes to the free block or the head the new block is linked in
/// after. The walk in the title reads the lists after the new block took
/// the owner's place; it goes the same way except that it stops at the
/// new block where this one would go on through the owner, so this one
/// ending means the title's does.
fn free_walk(pool: &Pool, owner: u16) -> Walk {
    let Some(node) = pool.owner(owner) else {
        return Walk::Off {
            index: owner,
            after: None,
        };
    };
    if node.unlinked() {
        return Walk::Ends;
    }
    for neighbour in [node.addr_prev, node.addr_next] {
        if pool.node(neighbour).is_none() {
            return Walk::Off {
                index: neighbour,
                after: Some(owner),
            };
        }
    }
    match (pool.is_free(node.addr_prev), pool.is_free(node.addr_next)) {
        (true, true) => {
            let next = pool.node(node.addr_next).expect("looked at above");
            return links_in(pool, node.addr_next, &[next.addr_next, next.free_next]);
        }
        (true, false) | (false, true) => return Walk::Ends,
        (false, false) => {}
    }
    let at = spare(pool);
    if pool.node(at).is_none() || at == pool.head || at == pool.sentinel {
        return Walk::NoSpare { at };
    }
    // The node the walk ends on, and the one before it.
    let mut end = (node.addr_prev, owner);
    if node.addr_prev < pool.first_free {
        let first_free = pool.first_free;
        let found = walk(pool, node.addr_prev, |n| {
            if n.addr_prev >= first_free {
                Step::Stop
            } else {
                Step::Next(n.addr_prev)
            }
        });
        match found {
            Ok((at, n)) => end = (n.addr_prev, at),
            Err(w) => return w,
        }
    }
    // It ends on a free block or the head, whose free_next is a node.
    let (at, after) = end;
    match pool.node(at) {
        Some(n) if at != pool.sentinel && pool.node(n.free_next).is_some() => Walk::Ends,
        _ => Walk::Off {
            index: at,
            after: Some(after),
        },
    }
}

/// Nodes two or more others name as their next in a list: `(node, by)`,
/// at most [`NAMED`]. In a sound pool there are none.
fn named_twice(pool: &Pool, next: impl Fn(&Node) -> u16) -> Vec<(u16, Vec<u16>)> {
    let mut by: Vec<Vec<u16>> = vec![Vec::new(); pool.count()];
    for i in 0..pool.count() {
        let n = pool.node(i as u16).unwrap();
        let to = next(&n);
        if !n.unlinked() && usize::from(to) < pool.count() {
            by[usize::from(to)].push(i as u16);
        }
    }
    by.into_iter()
        .enumerate()
        .filter(|(_, by)| by.len() > 1)
        .map(|(i, by)| (i as u16, by))
        .take(NAMED)
        .collect()
}

/// The log line's account of a walk that does not end.
fn describe(pool: &Pool, found: &Walk) -> String {
    match found {
        Walk::Ends => "it ends".to_owned(),
        Walk::Loops { path, from } => {
            let cycle = &path[*from..];
            let named: Vec<String> = cycle
                .iter()
                .take(NAMED)
                .map(|&i| pool.node(i).unwrap().text(i))
                .collect();
            format!(
                "it comes back to node {} after {} steps: a loop of {} nodes{} [{}]",
                cycle[0],
                path.len(),
                cycle.len(),
                if cycle.len() > NAMED {
                    format!(", the first {NAMED}")
                } else {
                    String::new()
                },
                named.join("; ")
            )
        }
        Walk::Off { index, after } => match after {
            Some(a) => format!(
                "it would read node {} (of {}) after node {}",
                link(*index),
                pool.count(),
                pool.node(*a).map_or_else(|| a.to_string(), |n| n.text(*a))
            ),
            None => format!(
                "it would start at node {} (of {})",
                link(*index),
                pool.count()
            ),
        },
        Walk::NoSpare { at } => format!(
            "no unused free-block node for the freed block: the title's search for one stops on node {} (of {}), {}",
            link(*at),
            pool.count(),
            if *at == pool.head {
                "the head, where the title stops on an int3 (title+0xAD52AB)"
            } else if *at == pool.sentinel {
                "the sentinel"
            } else {
                "past the table"
            }
        ),
    }
}

/// The node table and the pool's globals, as text for `stalls.log`.
/// Unused nodes are counted, not listed.
fn dump_text(why: &str, header_rva: usize, header: &[u8], pool: &Pool) -> String {
    let mut text = format!(
        "veh pool dump (LARP_VEH_FREELIST_GUARD): {why}\n  globals at title+{header_rva:#x}: {}\n  \
         nodes={} first_free={} head={} sentinel={}\n",
        header
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        pool.count(),
        pool.first_free,
        pool.head,
        pool.sentinel
    );
    for (what, list) in [
        ("addr_next", named_twice(pool, |n| n.addr_next)),
        ("free_next", named_twice(pool, |n| n.free_next)),
    ] {
        for (node, by) in list {
            let _ = writeln!(text, "  node {node} is the {what} of {by:?}");
        }
    }
    let _ = writeln!(
        text,
        "  node addr_next addr_prev free_next free_prev offset size tail"
    );
    let mut unused = 0;
    for i in 0..pool.count() {
        let n = pool.node(i as u16).unwrap();
        if n.unlinked() && n.offset == 0 && n.tail == 0 {
            unused += 1;
            continue;
        }
        let _ = writeln!(
            text,
            "  {i} {} {} {} {} {} {} {:#x}",
            link(n.addr_next),
            link(n.addr_prev),
            link(n.free_next),
            link(n.free_prev),
            n.offset,
            n.size,
            n.tail
        );
    }
    let _ = writeln!(
        text,
        "  ({unused} unused nodes not listed: size 0, every link none, offset 0)"
    );
    text
}

/// Whether a switch is on: `1`, `on`, `true` or `yes` is on; `0`, `off`,
/// `false`, `no` or an empty value is off; unset or anything else is
/// `default`.
pub(crate) fn on(value: Option<&str>, default: bool) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("" | "0" | "off" | "false" | "no") => false,
        _ => default,
    }
}

/// The two switches' values (`LARP_VEH_FREELIST_GUARD`,
/// `LARP_VEH_REALLOC_FREE`) as `(guard, realloc_free)`: the guard is on by
/// default, and the free-first rule follows the guard unless it is set.
fn switches(guard: Option<&str>, realloc_free: Option<&str>) -> (bool, bool) {
    let guard = on(guard, true);
    (guard, on(realloc_free, guard))
}

/// Whether to say a count's line: the first, then at powers of two.
fn say(count: u64) -> bool {
    count.is_power_of_two()
}

/// "Still linked" lines said in full a run; after them, their count at
/// powers of two.
const LINKED_FULL: u64 = 20;
/// Title frames a "still linked" line names, at most.
const CHAIN: usize = 8;

/// What to say for the `count`th "still linked" alloc of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Line {
    /// The line with the probe's detail.
    Full,
    /// Only the count.
    Count,
    /// Nothing.
    Quiet,
}

fn linked_line(count: u64) -> Line {
    if (1..=LINKED_FULL).contains(&count) {
        Line::Full
    } else if say(count) {
        Line::Count
    } else {
        Line::Quiet
    }
}

/// The record that owns node `owner`, of `records` (record `i` owns nodes
/// `i` and `i + records`): its index and whether the node is its second
/// buffer's.
fn record_of(owner: u16, records: u32) -> Option<(u32, bool)> {
    let owner = u32::from(owner);
    if owner < records {
        Some((owner, false))
    } else if owner < records.saturating_mul(2) {
        Some((owner - records, true))
    } else {
        None
    }
}

/// Bytes of one record.
const RECORD: usize = 48;

/// The fields of a record (`qword_14908EFF0`, 48 bytes each) the "still
/// linked" line gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Record {
    /// +0, +2: its two owner nodes.
    nodes: [u16; 2],
    /// +12, +14: its two buffers' sizes (`sub_140BC0530` zeroes the first
    /// before its alloc, `sub_140BC0670` the second).
    sizes: [u16; 2],
    /// +24: the reference count (u8).
    refs: u8,
    /// +36: entity handles in its list.
    handles: u32,
}

impl Record {
    fn read(b: &[u8; RECORD]) -> Self {
        let u16_at = |at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
        Self {
            nodes: [u16_at(0), u16_at(2)],
            sizes: [u16_at(12), u16_at(14)],
            refs: b[24],
            handles: u32::from_le_bytes(b[36..40].try_into().unwrap()),
        }
    }

    fn text(&self, index: u32, second: bool) -> String {
        format!(
            "record {index} ({} buffer): nodes {}/{} sizes {}/{} refs {} handles {}",
            if second { "second" } else { "first" },
            self.nodes[0],
            self.nodes[1],
            self.sizes[0],
            self.sizes[1],
            self.refs,
            self.handles
        )
    }
}

/// The calling thread, and the title's frames above us.
mod host {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
        fn RtlCaptureStackBackTrace(
            skip: u32,
            count: u32,
            frames: *mut *mut c_void,
            hash: *mut u32,
        ) -> u16;
    }

    pub(super) fn thread() -> u32 {
        // SAFETY: no arguments.
        unsafe { GetCurrentThreadId() }
    }

    /// The return addresses on this thread's stack that lie in the title
    /// (`base`, `size` bytes), nearest first, as offsets in it.
    pub(super) fn title_chain(base: usize, size: usize) -> Vec<usize> {
        let mut frames = [std::ptr::null_mut(); 32];
        // SAFETY: room for the frames asked for.
        let n = unsafe {
            RtlCaptureStackBackTrace(
                0,
                frames.len() as u32,
                frames.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        frames[..usize::from(n)]
            .iter()
            .map(|&f| f as usize)
            .filter(|&f| f >= base && f - base < size)
            .map(|f| f - base)
            .take(super::CHAIN)
            .collect()
    }
}

fn chain_text(chain: &[usize]) -> String {
    if chain.is_empty() {
        return "none".to_owned();
    }
    chain
        .iter()
        .map(|f| format!("title+{f:#x}"))
        .collect::<Vec<_>>()
        .join(" < ")
}

/// Where the pool's globals are in the image, and the switches.
struct Places {
    base: usize,
    image_size: usize,
    layout: VehFreeList,
    realloc_free: bool,
}

static PLACES: OnceLock<Places> = OnceLock::new();
/// The three functions as they were.
static FIRST_FIT: AtomicUsize = AtomicUsize::new(0);
static LAST_FIT: AtomicUsize = AtomicUsize::new(0);
static FREE: AtomicUsize = AtomicUsize::new(0);
/// Walks refused, allocs for a linked owner, and the dumps written.
static REFUSED: AtomicU64 = AtomicU64::new(0);
static LINKED: AtomicU64 = AtomicU64::new(0);
static DUMPED_LOOP: AtomicBool = AtomicBool::new(false);
static DUMPED_LINKED: AtomicBool = AtomicBool::new(false);

/// Runs `f` with the pool as the title's globals give it now; `None` before
/// the title made it.
///
/// # Safety
/// Called under the pool's lock (title+0x76B8E70), by a caller of one of
/// the three functions.
unsafe fn with_pool<T>(p: &Places, f: impl FnOnce(&Pool, &[u8]) -> T) -> Option<T> {
    // SAFETY: the title's globals in its mapped image; the lock is held, so
    // nothing writes them meanwhile.
    unsafe {
        let v = &p.layout;
        let count = ((p.base + v.count) as *const u32).read() as usize;
        let table = ((p.base + v.table) as *const usize).read();
        // The title sign-extends links before indexing. Even an in-range
        // link with bit 15 set would access memory outside this table.
        if table == 0
            || count == 0
            || count > i16::MAX as usize + 1
            || table.checked_add(count * NODE).is_none()
        {
            return None;
        }
        let pool = Pool {
            nodes: std::slice::from_raw_parts(table as *const u8, count * NODE),
            first_free: ((p.base + v.first_free) as *const u16).read(),
            head: ((p.base + v.head) as *const u16).read(),
            sentinel: ((p.base + v.sentinel) as *const u16).read(),
        };
        let header = std::slice::from_raw_parts((p.base + v.header) as *const u8, v.header_len);
        Some(f(&pool, header))
    }
}

/// The record that owns node `owner`, as the title's globals give it now;
/// `None` before the title made the records, or for a node no record owns.
///
/// # Safety
/// As [`with_pool`].
unsafe fn record(p: &Places, owner: u16) -> Option<(u32, bool, Record)> {
    // SAFETY: the title's globals in its mapped image; the record is in the
    // table the title made for `records` of them.
    unsafe {
        let records = ((p.base + p.layout.record_count) as *const u32).read();
        let (index, second) = record_of(owner, records)?;
        let table = ((p.base + p.layout.records) as *const usize).read();
        if table == 0 {
            return None;
        }
        let mut bytes = [0; RECORD];
        image::read(table.checked_add(RECORD * index as usize)?, &mut bytes)
            .then(|| (index, second, Record::read(&bytes)))
    }
}

/// Appends `text` to `stalls.log` in `LARP_DATA_DIR` (the runner copies it
/// into the run as `larp-stalls.log`), as larp-gpu's stall reports do.
fn to_stalls_log(text: &str) {
    use std::io::Write;
    let Some(dir) = std::env::var_os("LARP_DATA_DIR") else {
        tracing::warn!("veh pool: no LARP_DATA_DIR, so no dump");
        return;
    };
    let path = std::path::Path::new(&dir).join("stalls.log");
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        Ok(mut file) => {
            let _ = file.write_all(text.as_bytes());
            tracing::warn!(
                "veh pool: the node table and the pool's globals are in {} (larp-stalls.log in the run)",
                path.display()
            );
        }
        Err(e) => tracing::warn!("veh pool: no dump: {}: {e}", path.display()),
    }
}

/// A walk that would not end: said, dumped once, counted.
fn refused(what: &str, pool: &Pool, header: &[u8], p: &Places, found: &Walk) {
    let count = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    let account = describe(pool, found);
    if say(count) {
        tracing::warn!(
            "veh pool: {what}: {account}; not run, the title gets its own \"no room\" (or the block stays taken) \
             (LARP_VEH_FREELIST_GUARD; {count} walks refused this run)"
        );
    }
    if !DUMPED_LOOP.swap(true, Ordering::Relaxed) {
        to_stalls_log(&dump_text(
            &format!("{what}: {account}"),
            p.layout.header,
            header,
            pool,
        ));
    }
}

/// The guarded free: `Ok` when the title's free ran (or had nothing to do),
/// `Err` when its walk would not have ended and it did not run.
///
/// # Safety
/// As [`with_pool`].
unsafe fn free_checked(p: &Places, owner: u64) -> Result<u64, ()> {
    // SAFETY: by contract.
    let refuse = unsafe {
        with_pool(p, |pool, header| {
            let found = free_walk(pool, owner as u16);
            let refuse = found != Walk::Ends;
            if refuse {
                refused(
                    &format!("the free of owner node {} (sub_140AD5100)", owner as u16),
                    pool,
                    header,
                    p,
                    &found,
                );
            }
            refuse
        })
    };
    if refuse != Some(false) {
        return Err(());
    }
    // SAFETY: the function as it was, with its own argument.
    let original: extern "system" fn(u64) -> u64 =
        unsafe { std::mem::transmute(FREE.load(Ordering::Acquire)) };
    Ok(original(owner))
}

/// In place of `sub_140AD5100(owner)`.
extern "system" fn freed(owner: u64) -> u64 {
    let p = PLACES.get().expect("placed after the places");
    // SAFETY: the title's callers hold the lock.
    crate::vehlock::held(|| unsafe { free_checked(p, owner) }.unwrap_or(0))
}

/// An alloc (first or last fit): the owner's state looked at, then the
/// walk; the title's function runs if it would end.
fn alloc(
    original: &AtomicUsize,
    which: &str,
    owner: u64,
    size: u64,
    walk_of: fn(&Pool, u32) -> Walk,
) -> u64 {
    let p = PLACES.get().expect("placed after the places");
    let index = owner as u16;
    // SAFETY: the title's callers hold the lock.
    let Some(node) = (unsafe {
        with_pool(p, |pool, header| {
            let Some(node) = pool.owner(index) else {
                refused(
                    "invalid allocation owner",
                    pool,
                    header,
                    p,
                    &Walk::Off { index, after: None },
                );
                return None;
            };
            Some(node)
        })
    })
    .flatten() else {
        return 0;
    };
    if !node.unlinked() {
        let count = LINKED.fetch_add(1, Ordering::Relaxed) + 1;
        let line = linked_line(count);
        let probe = if line == Line::Full {
            // SAFETY: as above.
            let owner_record = unsafe { record(p, index) }.map_or_else(
                || "no record".to_owned(),
                |(i, second, r)| r.text(i, second),
            );
            format!(
                "; thread {}, {owner_record}, title chain {}",
                host::thread(),
                chain_text(&host::title_chain(p.base, p.image_size))
            )
        } else {
            String::new()
        };
        let what = format!(
            "an alloc ({which}) of {size} for owner node {} that is still linked, never freed ({count} this run{probe})",
            node.text(index)
        );
        let then = if p.realloc_free {
            "it is freed first (LARP_VEH_REALLOC_FREE)"
        } else {
            "linking it again breaks the pool's lists (LARP_VEH_REALLOC_FREE=1 frees it first)"
        };
        match line {
            Line::Full if count == LINKED_FULL => tracing::warn!(
                "veh pool: {what}: {then} (LARP_VEH_FREELIST_GUARD; the next ones are counted, not said)"
            ),
            Line::Full => tracing::warn!("veh pool: {what}: {then} (LARP_VEH_FREELIST_GUARD)"),
            Line::Count => tracing::warn!(
                "veh pool: {count} allocs for a still-linked owner node this run, the first {LINKED_FULL} said in \
                 full: {then} (LARP_VEH_FREELIST_GUARD)"
            ),
            Line::Quiet => {}
        }
        if !DUMPED_LINKED.swap(true, Ordering::Relaxed) {
            // SAFETY: as above.
            unsafe {
                with_pool(p, |pool, header| {
                    to_stalls_log(&dump_text(&what, p.layout.header, header, pool))
                })
            };
        }
        if p.realloc_free {
            // SAFETY: as above.
            if unsafe { free_checked(p, owner) }.is_err() {
                return 0;
            }
        }
    }
    // SAFETY: as above.
    let refuse = unsafe {
        with_pool(p, |pool, header| {
            let found = walk_of(pool, size as u32);
            let refuse = found != Walk::Ends;
            if refuse {
                refused(
                    &format!(
                        "the alloc ({which}) of {} for owner node {index}",
                        size as u32
                    ),
                    pool,
                    header,
                    p,
                    &found,
                );
            }
            refuse
        })
    };
    if refuse != Some(false) {
        return 0;
    }
    // SAFETY: the function as it was, with its own arguments.
    let original: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(original.load(Ordering::Acquire)) };
    original(owner, size)
}

/// In place of `sub_142626830(owner, size) -> found`.
extern "system" fn first_fit_alloc(owner: u64, size: u64) -> u64 {
    crate::vehlock::held(|| {
        alloc(
            &FIRST_FIT,
            "first fit, sub_142626830",
            owner,
            size,
            first_fit,
        )
    })
}

/// In place of `sub_142626930(owner, size) -> found`.
extern "system" fn last_fit_alloc(owner: u64, size: u64) -> u64 {
    crate::vehlock::held(|| alloc(&LAST_FIT, "last fit, sub_142626930", owner, size, last_fit))
}

fn verified(base: usize, image_size: usize, v: &VehFreeList) -> bool {
    let entries = [v.free, v.first_fit, v.last_fit];
    // The header includes all globals except the records pointer.
    let fits = |rva: usize, len: usize| rva.checked_add(len).is_some_and(|end| end <= image_size);
    if base.checked_add(image_size).is_none()
        || !fits(v.header, v.header_len)
        || !fits(v.records, size_of::<usize>())
        || entries.iter().any(|f| !fits(f.rva, f.entry.len()))
    {
        tracing::warn!("veh pool: title image does not contain the required sites");
        return false;
    }
    image::verify_entries(base, &entries)
}

/// Detours the pool's two allocs and its free in the image at `base`, if a
/// switch is on and it is a build we have them for. Call before the title
/// runs.
pub fn install(blake3_hex: &str, base: usize, image_size: usize) {
    let (guard, realloc_free) = switches(
        std::env::var("LARP_VEH_FREELIST_GUARD").ok().as_deref(),
        std::env::var("LARP_VEH_REALLOC_FREE").ok().as_deref(),
    );
    if !guard && !realloc_free {
        tracing::info!(
            "veh pool: LARP_VEH_FREELIST_GUARD=0: the vehicle buffer pool's walks are not guarded"
        );
        return;
    }
    if realloc_free && !guard {
        tracing::info!(
            "veh pool: LARP_VEH_REALLOC_FREE frees through the guarded free: LARP_VEH_FREELIST_GUARD is on too"
        );
    }
    if !blake3_hex.eq_ignore_ascii_case(image::BUILD) {
        tracing::warn!("veh pool: unsupported title build");
        return;
    }
    let v = TABLE;
    if !verified(base, image_size, &v) {
        return;
    }
    if PLACES
        .set(Places {
            base,
            image_size,
            layout: v,
            realloc_free,
        })
        .is_err()
    {
        tracing::warn!("veh pool: hooks already initialized");
        return;
    }
    // The allocs depend on the guarded free. Never fall back to an
    // unverified title function when installing its trampoline fails.
    for (f, hook, original, name) in [
        (
            &v.free,
            freed as *const () as usize,
            &FREE,
            "free sub_140AD5100",
        ),
        (
            &v.first_fit,
            first_fit_alloc as *const () as usize,
            &FIRST_FIT,
            "first fit sub_142626830",
        ),
        (
            &v.last_fit,
            last_fit_alloc as *const () as usize,
            &LAST_FIT,
            "last fit sub_142626930",
        ),
    ] {
        // SAFETY: the table is for this exact image (its hash), mapped at `base`; the entry is
        // compared by the call; the hook has the function's signature; no title code runs yet.
        if let Err(e) =
            unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) }
        {
            tracing::warn!(
                "veh pool: {name} at title+{:#x} not placed: {e}, skipping remaining hooks",
                f.rva
            );
            return;
        }
    }
    tracing::info!(
        "veh pool: walks of the vehicle buffer pool's lists are capped at its node count; a walk that would not end \
         is not run and the title gets \"no room\" (LARP_VEH_FREELIST_GUARD, on by default; all 3 functions \
         detoured; \
         allocs for a still-linked owner node {})",
        if realloc_free {
            "free it first (LARP_VEH_REALLOC_FREE)"
        } else {
            "are said, not changed"
        }
    );
}

#[cfg(test)]
mod tests;
