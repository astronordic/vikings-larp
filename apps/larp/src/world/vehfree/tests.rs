use super::*;

#[test]
fn all_three_vehicle_entries_must_match_and_fit_the_image() {
    let mut v = TABLE;
    let mut bytes = Vec::new();
    for f in [&mut v.free, &mut v.first_fit, &mut v.last_fit] {
        f.rva = bytes.len();
        bytes.extend_from_slice(f.entry);
    }
    v.header = bytes.len();
    v.records = v.header;
    bytes.resize(v.header + v.header_len, 0);
    let base = bytes.as_ptr() as usize;
    assert!(verified(base, bytes.len(), &v));
    assert!(!verified(base, bytes.len() - 1, &v));
    assert!(!verified(usize::MAX, bytes.len(), &v));
    for i in 0..v.header {
        bytes[i] ^= 1;
        assert!(!verified(base, bytes.len(), &v));
        bytes[i] ^= 1;
    }
}

#[test]
fn missing_or_unindexable_node_tables_never_reach_the_title_free() {
    // Copy the title's header layout, placing it at offset zero.
    let mut layout = TABLE;
    layout.count -= layout.header;
    layout.table -= layout.header;
    layout.first_free -= layout.header;
    layout.head -= layout.header;
    layout.sentinel -= layout.header;
    layout.header = 0;
    let mut header = [0u64; 6];
    let p = Places {
        base: header.as_mut_ptr() as usize,
        image_size: std::mem::size_of_val(&header),
        layout,
        realloc_free: true,
    };
    let nodes = Model::new(1, 100).bytes();
    let address = nodes.as_ptr() as u64;
    for (count, table) in [(7u64, 0), (0, address), (0x8001, address), (7, u64::MAX)] {
        header[0] = count << 32;
        header[1] = table;
        // SAFETY: exclusively owned header, invalid tables must be
        // rejected before reading any nodes or calling a trampoline.
        assert_eq!(unsafe { with_pool(&p, |pool, _| pool.count()) }, None);
    }
    header[0] = 7 << 32;
    header[1] = address;
    header[2] = 2 << 48;
    header[3] = 5 | (6 << 16);
    // SAFETY: header and all seven nodes live through the walk.
    assert_eq!(
        unsafe { with_pool(&p, |pool, _| first_fit(pool, 100)) },
        Some(Walk::Ends)
    );
    std::hint::black_box(&header);
}

#[test]
fn reserved_nodes_are_never_owners() {
    let m = Model::new(4, 1000);
    for index in [m.first_free, m.head, m.sentinel, NONE] {
        assert_eq!(
            m.check(|p| free_walk(p, index)),
            Walk::Off { index, after: None }
        );
    }
}

/// The pool's lists as the title keeps them, in memory: a model of
/// `sub_145BA9270` (init), `sub_142626830` (alloc), `sub_140AD5100`
/// with `sub_140AD52F0` (free, merge), from their disassembly.
struct Model {
    nodes: Vec<Node>,
    first_free: u16,
    head: u16,
    sentinel: u16,
    /// What a write past the table lands on (the title's would land
    /// on whatever lies there).
    outside: Node,
}

const UNUSED: Node = Node {
    addr_next: NONE,
    addr_prev: NONE,
    free_next: NONE,
    free_prev: NONE,
    offset: 0,
    size: 0,
    tail: 0,
};

impl Model {
    fn new(records: u16, arena: u32) -> Self {
        let count = 4 * records + 3;
        let mut m = Self {
            nodes: vec![UNUSED; usize::from(count)],
            first_free: 2 * records,
            head: count - 2,
            sentinel: count - 1,
            outside: UNUSED,
        };
        let (h, s, b) = (m.head, m.sentinel, m.first_free);
        m.n(h).free_next = b;
        m.n(h).addr_next = b;
        m.n(s).free_prev = b;
        m.n(s).addr_prev = b;
        *m.n(b) = Node {
            addr_next: s,
            addr_prev: h,
            free_next: s,
            free_prev: h,
            offset: 0,
            size: arena,
            tail: 0,
        };
        m
    }

    fn n(&mut self, at: u16) -> &mut Node {
        match self.nodes.get_mut(usize::from(at)) {
            Some(n) => n,
            None => &mut self.outside,
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(self.nodes.len() * NODE);
        for n in &self.nodes {
            for v in [n.addr_next, n.addr_prev, n.free_next, n.free_prev] {
                b.extend(v.to_le_bytes());
            }
            b.extend(n.offset.to_le_bytes());
            b.extend(n.size.to_le_bytes());
            b.extend(n.tail.to_le_bytes());
        }
        b
    }

    fn check<T>(&self, f: impl FnOnce(&Pool) -> T) -> T {
        let bytes = self.bytes();
        f(&Pool {
            nodes: &bytes,
            first_free: self.first_free,
            head: self.head,
            sentinel: self.sentinel,
        })
    }

    fn unlink_free(&mut self, v: u16) {
        let (p, nx) = (self.n(v).free_prev, self.n(v).free_next);
        self.n(p).free_next = nx;
        self.n(nx).free_prev = p;
        let n = self.n(v);
        (n.addr_next, n.addr_prev, n.free_next, n.free_prev) = (NONE, NONE, NONE, NONE);
    }

    /// `sub_142626830`; `None` where the title would not come back.
    fn alloc(&mut self, a: u16, size: u32) -> Option<bool> {
        if self.check(|p| first_fit(p, size)) != Walk::Ends {
            return None;
        }
        let mut v = self.n(self.head).free_next;
        if v == self.sentinel {
            return Some(false);
        }
        while self.n(v).size < size {
            v = self.n(v).free_next;
            if v == self.sentinel {
                return Some(false);
            }
        }
        let exact = self.n(v).size == size;
        self.n(a).size = size;
        self.n(v).size -= size;
        self.n(a).offset = self.n(v).offset;
        self.n(v).offset += size;
        let vp = self.n(v).addr_prev;
        self.n(a).addr_prev = vp;
        self.n(vp).addr_next = a;
        if exact {
            let vn = self.n(v).addr_next;
            self.n(a).addr_next = vn;
            self.n(vn).addr_prev = a;
            self.unlink_free(v);
        } else {
            self.n(a).addr_next = v;
            self.n(v).addr_prev = a;
        }
        Some(true)
    }

    fn is_free(&self, x: u16) -> bool {
        x >= self.first_free && x != self.head && x != self.sentinel
    }

    fn merge(&mut self, a1: u16, a2: u16) {
        let gone = if a1 < self.first_free {
            self.n(a2).size += self.n(a1).size;
            self.n(a2).offset = self.n(a1).offset;
            self.n(a1).size = 0;
            let p = self.n(a1).addr_prev;
            self.n(a2).addr_prev = p;
            self.n(p).addr_next = a2;
            a1
        } else {
            self.n(a1).size += self.n(a2).size;
            self.n(a2).size = 0;
            let nx = self.n(a2).addr_next;
            self.n(a1).addr_next = nx;
            self.n(nx).addr_prev = a1;
            if a2 >= self.first_free {
                let f = self.n(a2).free_next;
                self.n(a1).free_next = f;
                self.n(f).free_prev = a1;
            }
            a2
        };
        let n = self.n(gone);
        (n.addr_next, n.addr_prev, n.free_next, n.free_prev) = (NONE, NONE, NONE, NONE);
    }

    /// `sub_140AD5100`; `None` where the title would not come back or
    /// would write past the table.
    fn free(&mut self, a: u16) -> Option<()> {
        if self.check(|p| free_walk(p, a)) != Walk::Ends {
            return None;
        }
        let n = *self.n(a);
        if n.unlinked() {
            return Some(());
        }
        let (prev, next) = (n.addr_prev, n.addr_next);
        if self.is_free(prev) {
            self.merge(prev, a);
            if self.is_free(next) {
                self.merge(prev, next);
            }
            return Some(());
        }
        if self.is_free(next) {
            self.merge(a, next);
            return Some(());
        }
        let r =
            (self.first_free..self.sentinel).find(|&r| self.nodes[usize::from(r)].size == 0)?;
        if r == self.head {
            return None;
        }
        self.n(r).size = n.size;
        self.n(r).offset = n.offset;
        self.n(a).size = 0;
        self.n(r).addr_next = next;
        self.n(r).addr_prev = prev;
        self.n(a).addr_next = NONE;
        self.n(a).addr_prev = NONE;
        self.n(prev).addr_next = r;
        self.n(next).addr_prev = r;
        let mut i = prev;
        while i < self.first_free {
            i = self.n(i).addr_prev;
        }
        let f = self.n(i).free_next;
        self.n(r).free_prev = i;
        self.n(r).free_next = f;
        self.n(i).free_next = r;
        self.n(f).free_prev = r;
        Some(())
    }

    /// Every free block reachable from the head, the sentinel at the end.
    fn sound(&self) -> bool {
        self.check(|p| {
            let mut at = p.node(p.head).unwrap().free_next;
            for _ in 0..p.count() {
                if at == p.sentinel {
                    return true;
                }
                match p.node(at) {
                    Some(n) => at = n.free_next,
                    None => return false,
                }
            }
            false
        })
    }
}

/// A small deterministic generator (xorshift).
struct Rand(u64);
impl Rand {
    fn next(&mut self, below: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % below
    }
}

/// How a model run ended.
#[derive(Debug)]
enum End {
    /// Sound after every step.
    Sound,
    /// The lists broke (a free-list loop, a link past the table) and no
    /// walk was refused yet.
    Broken,
    /// The guard refused a walk: alloc (true) or free (false), and how.
    Refused(bool, Walk),
}

/// 400 random allocs and frees over 16 owner nodes; with `double`,
/// sometimes an alloc for a node still linked (the race), and with
/// `free_first`, the alloc frees such a node first. With `on_broken`
/// it goes on after the lists broke, until a walk is refused.
fn run(seed: u64, double: bool, free_first: bool, on_broken: bool) -> End {
    let mut m = Model::new(8, 2000);
    let mut r = Rand(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut broken = false;
    for _ in 0..400 {
        let o = r.next(16) as u16;
        let size = 1 + r.next(199) as u32;
        let linked = !m.nodes[usize::from(o)].unlinked();
        let mut free = linked;
        if linked && double && r.next(50) == 0 {
            if free_first && m.free(o).is_none() {
                return End::Refused(false, m.check(|p| free_walk(p, o)));
            }
            free = false;
        }
        let came_back = if free {
            m.free(o)
        } else {
            m.alloc(o, size).map(|_| ())
        };
        if came_back.is_none() {
            return End::Refused(
                !free,
                m.check(|p| {
                    if free {
                        free_walk(p, o)
                    } else {
                        first_fit(p, size)
                    }
                }),
            );
        }
        if !m.sound() {
            broken = true;
            if !on_broken {
                return End::Broken;
            }
        }
    }
    if broken { End::Broken } else { End::Sound }
}

#[test]
fn the_model_stays_sound_without_a_double_alloc() {
    for seed in 0..200 {
        let end = run(seed, false, false, false);
        assert!(matches!(end, End::Sound), "seed {seed}: {end:?}");
    }
}

#[test]
fn a_double_alloc_breaks_the_lists_and_freeing_first_does_not() {
    let broken = (0..200)
        .filter(|&seed| !matches!(run(seed, true, false, false), End::Sound))
        .count();
    assert!(broken > 100, "{broken} of 200 runs broke");
    for seed in 0..200 {
        let end = run(seed, true, true, false);
        assert!(matches!(end, End::Sound), "seed {seed}: {end:?}");
    }
}

/// Two threads grow owner node `o` with `sub_140BC0380`'s three
/// steps each: the unlocked size check, the free (if too small), the
/// alloc (if too small). Unlocked, the six steps interleave at random;
/// `locked` models the stronger case of serializing an entire grow. Between
/// rounds a random owner is freed, so the pool keeps changing. `true`
/// while the lists stay sound and no node is linked twice.
fn grows(seed: u64, locked: bool) -> bool {
    let mut m = Model::new(8, 4000);
    let mut r = Rand(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    for _ in 0..300 {
        let o = r.next(16) as u16;
        let wants = [1 + r.next(199) as u32, 1 + r.next(199) as u32];
        let (mut step, mut grow) = ([0usize; 2], [false; 2]);
        while step != [3, 3] {
            let t = match (locked, step) {
                (true, [s, _]) if s < 3 => 0,
                (true, _) => 1,
                (false, [3, _]) => 1,
                (false, [_, 3]) => 0,
                (false, _) => r.next(2) as usize,
            };
            let ok = match step[t] {
                0 => {
                    grow[t] = m.nodes[usize::from(o)].size < wants[t];
                    true
                }
                1 if grow[t] => m.free(o).is_some(),
                2 if grow[t] => m.alloc(o, wants[t]).is_some(),
                _ => true,
            };
            step[t] += 1;
            if !ok || !m.sound() || !m.check(|p| named_twice(p, |n| n.addr_next)).is_empty() {
                return false;
            }
        }
        if r.next(3) == 0 && m.free(r.next(16) as u16).is_none() {
            return false;
        }
    }
    true
}

#[test]
fn grows_under_the_lock_keep_the_lists_sound() {
    let broken = (0..200).filter(|&seed| !grows(seed, false)).count();
    assert!(broken > 50, "{broken} of 200 unlocked runs broke");
    for seed in 0..200 {
        assert!(grows(seed, true), "seed {seed}: a locked run broke");
    }
}

#[test]
fn the_guard_refuses_the_loops_a_double_alloc_makes() {
    let ends: Vec<End> = (0..200).map(|seed| run(seed, true, false, true)).collect();
    let alloc_loops = ends
        .iter()
        .filter(|e| matches!(e, End::Refused(true, Walk::Loops { .. })))
        .count();
    let free_refused = ends
        .iter()
        .filter(|e| matches!(e, End::Refused(false, _)))
        .count();
    assert!(alloc_loops > 0, "no alloc walk loop in 200 runs: {ends:?}");
    assert!(free_refused > 0, "no free walk refused in 200 runs");
    // The loop named is one: its first node is where it came back to.
    for end in &ends {
        if let End::Refused(_, Walk::Loops { path, from }) = end {
            let last = *path.last().unwrap();
            assert!(path[*from..].contains(&last));
        }
    }
    // The forward and backward walks of a sound pool end, found or not.
    let mut sound = Model::new(4, 1000);
    sound.alloc(0, 100).unwrap();
    sound.alloc(1, 100).unwrap();
    assert_eq!(sound.check(|p| first_fit(p, 10)), Walk::Ends);
    assert_eq!(sound.check(|p| first_fit(p, 5000)), Walk::Ends);
    assert_eq!(sound.check(|p| last_fit(p, 5000)), Walk::Ends);
}

/// A table of free blocks linked 2 -> 3 -> 4 -> 2 (forward) and the
/// same backward, head 5, sentinel 6, the head's links into the loop.
fn looped() -> Model {
    let mut m = Model::new(1, 0);
    m.nodes = vec![UNUSED; 7];
    (m.first_free, m.head, m.sentinel) = (2, 5, 6);
    for (i, next, prev) in [(2u16, 3u16, 4u16), (3, 4, 2), (4, 2, 3)] {
        *m.n(i) = Node {
            addr_next: next,
            addr_prev: prev,
            free_next: next,
            free_prev: prev,
            offset: 0,
            size: 10,
            tail: 0,
        };
    }
    m.n(5).free_next = 2;
    m.n(6).free_prev = 4;
    m
}

#[test]
fn both_fits_refuse_a_loop_and_name_its_nodes() {
    let m = looped();
    assert_eq!(
        m.check(|p| first_fit(p, 11)),
        Walk::Loops {
            path: vec![2, 3, 4],
            from: 0
        }
    );
    assert_eq!(
        m.check(|p| last_fit(p, 11)),
        Walk::Loops {
            path: vec![4, 3, 2],
            from: 0
        }
    );
    // Room in the loop: the title's walk stops at the first block.
    assert_eq!(m.check(|p| first_fit(p, 10)), Walk::Ends);
    let text = m.check(|p| describe(p, &first_fit(p, 11)));
    assert!(text.contains("a loop of 3 nodes"), "{text}");
    assert!(
        text.contains("2: offset=0 size=10 addr=4<>3 free=4<>3"),
        "{text}"
    );
}

#[test]
fn a_link_past_the_table_is_refused() {
    let mut m = looped();
    m.n(3).free_next = 40;
    assert_eq!(
        m.check(|p| first_fit(p, 11)),
        Walk::Off {
            index: 40,
            after: Some(3)
        }
    );
    m.n(5).free_next = NONE;
    assert_eq!(
        m.check(|p| first_fit(p, 11)),
        Walk::Off {
            index: NONE,
            after: None
        }
    );
}

#[test]
fn the_free_walk_ends_at_a_free_block_or_the_head() {
    // Owners 0..7 (four records), arena 1000: 0, 1, 2 allocated in
    // address order, the rest free.
    let mut m = Model::new(4, 1000);
    for o in 0..3 {
        m.alloc(o, 100).unwrap();
    }
    // Owner 1: neighbours 0 and 2 are owners, so it walks to the head.
    assert_eq!(m.check(|p| free_walk(p, 1)), Walk::Ends);
    // Owner 2: next is the free block, so it merges and does not walk.
    assert_eq!(m.check(|p| free_walk(p, 2)), Walk::Ends);
    // Not linked: nothing to do.
    assert_eq!(m.check(|p| free_walk(p, 5)), Walk::Ends);
    m.free(1).unwrap();
    assert!(m.sound());
}

#[test]
fn the_free_walk_refuses_a_loop_of_owners_and_an_end_on_the_sentinel() {
    let mut m = Model::new(4, 1000);
    for o in 0..3 {
        m.alloc(o, 100).unwrap();
    }
    // 1's walk goes 0 -> ...; make 0's addr_prev 1 (a loop of owners).
    m.n(0).addr_prev = 1;
    assert_eq!(
        m.check(|p| free_walk(p, 1)),
        Walk::Loops {
            path: vec![0, 1],
            from: 0
        }
    );
    m.n(0).addr_prev = m.sentinel;
    let sentinel = m.sentinel;
    assert_eq!(
        m.check(|p| free_walk(p, 1)),
        Walk::Off {
            index: sentinel,
            after: Some(0)
        }
    );
    m.n(0).addr_prev = 70;
    assert_eq!(
        m.check(|p| free_walk(p, 1)),
        Walk::Off {
            index: 70,
            after: Some(0)
        }
    );
    // A neighbour past the table.
    m.n(1).addr_next = 90;
    assert_eq!(
        m.check(|p| free_walk(p, 1)),
        Walk::Off {
            index: 90,
            after: Some(1)
        }
    );
}

#[test]
fn a_found_block_with_a_link_past_the_table_is_refused() {
    // Owners 0..7, free-block nodes 8..16, head 17, sentinel 18: one
    // free block, node 8, of 1000.
    let fresh = || Model::new(4, 1000);
    let m = fresh();
    for size in [10, 1000] {
        assert_eq!(m.check(|p| first_fit(p, size)), Walk::Ends);
        assert_eq!(m.check(|p| last_fit(p, size)), Walk::Ends);
    }
    // First fit links the owner in before the block: its addr_prev,
    // always.
    let mut m = fresh();
    m.n(8).addr_prev = NONE;
    assert_eq!(
        m.check(|p| first_fit(p, 10)),
        Walk::Off {
            index: NONE,
            after: Some(8)
        }
    );
    assert_eq!(
        m.check(|p| first_fit(p, 1000)),
        Walk::Off {
            index: NONE,
            after: Some(8)
        }
    );
    // Last fit takes it only on an exact fit.
    assert_eq!(m.check(|p| last_fit(p, 10)), Walk::Ends);
    assert_eq!(
        m.check(|p| last_fit(p, 1000)),
        Walk::Off {
            index: NONE,
            after: Some(8)
        }
    );
    // Last fit links the owner in after the block: its addr_next,
    // always; first fit only on an exact fit.
    let mut m = fresh();
    m.n(8).addr_next = 40;
    assert_eq!(
        m.check(|p| last_fit(p, 10)),
        Walk::Off {
            index: 40,
            after: Some(8)
        }
    );
    assert_eq!(m.check(|p| first_fit(p, 10)), Walk::Ends);
    assert_eq!(
        m.check(|p| first_fit(p, 1000)),
        Walk::Off {
            index: 40,
            after: Some(8)
        }
    );
    // The free links: only an exact fit takes the block out.
    for free_link in [true, false] {
        let mut m = fresh();
        if free_link {
            m.n(8).free_prev = 0x8000;
        } else {
            m.n(8).free_next = 0x8000;
        }
        assert_eq!(m.check(|p| first_fit(p, 10)), Walk::Ends);
        assert_eq!(m.check(|p| last_fit(p, 10)), Walk::Ends);
        assert_eq!(
            m.check(|p| first_fit(p, 1000)),
            Walk::Off {
                index: 0x8000,
                after: Some(8)
            }
        );
        assert_eq!(
            m.check(|p| last_fit(p, 1000)),
            Walk::Off {
                index: 0x8000,
                after: Some(8)
            }
        );
    }
    // The log line names the block.
    let mut m = fresh();
    m.n(8).addr_prev = NONE;
    let text = m.check(|p| describe(p, &first_fit(p, 10)));
    assert!(
        text.contains("it would read node - (of 19) after node 8: offset=0 size=1000"),
        "{text}"
    );
}

#[test]
fn a_free_between_two_free_blocks_checks_the_next_ones_links() {
    // Owners 0, 1, 2 in address order, then 1 freed: head, 0, 9 (free),
    // 2, 8 (free), sentinel. Owner 2 has a free block on both sides.
    let mut m = Model::new(4, 1000);
    for o in 0..3 {
        m.alloc(o, 100).unwrap();
    }
    m.free(1).unwrap();
    assert!(m.sound());
    assert_eq!((m.nodes[2].addr_prev, m.nodes[2].addr_next), (9, 8));
    assert_eq!(m.check(|p| free_walk(p, 2)), Walk::Ends);
    let sound = m.nodes.clone();
    m.n(8).free_next = NONE;
    assert_eq!(
        m.check(|p| free_walk(p, 2)),
        Walk::Off {
            index: NONE,
            after: Some(8)
        }
    );
    // Owner 0 merges with one block only: the next block's links are
    // not used.
    assert_eq!(m.check(|p| free_walk(p, 0)), Walk::Ends);
    m.nodes.clone_from(&sound);
    m.n(8).addr_next = 50;
    assert_eq!(
        m.check(|p| free_walk(p, 2)),
        Walk::Off {
            index: 50,
            after: Some(8)
        }
    );
    m.nodes.clone_from(&sound);
    m.free(2).unwrap();
    assert!(m.sound());
}

#[test]
fn a_free_with_no_unused_free_block_node_is_refused() {
    // Owners 0, 1, 2 in address order: owner 1 needs an unused
    // free-block node (9 now).
    let mut m = Model::new(4, 1000);
    for o in 0..3 {
        m.alloc(o, 100).unwrap();
    }
    assert_eq!(m.check(spare), 9);
    assert_eq!(m.check(|p| free_walk(p, 1)), Walk::Ends);
    // Every free-block node in use: the search stops on the head.
    for i in 9..17 {
        m.n(i).size = 1;
    }
    let (head, count) = (m.head, m.nodes.len() as u16);
    assert_eq!(m.check(|p| free_walk(p, 1)), Walk::NoSpare { at: head });
    let text = m.check(|p| describe(p, &free_walk(p, 1)));
    assert!(
        text.contains("stops on node 17 (of 19), the head, where the title stops on an int3"),
        "{text}"
    );
    // Owners next to a free block merge and need none.
    assert_eq!(m.check(|p| free_walk(p, 2)), Walk::Ends);
    // Head and sentinel of a size too: past the table.
    m.n(head).size = 1;
    let sentinel = m.sentinel;
    m.n(sentinel).size = 1;
    assert_eq!(m.check(|p| free_walk(p, 1)), Walk::NoSpare { at: count });
    m.n(sentinel).size = 0;
    assert_eq!(m.check(|p| free_walk(p, 1)), Walk::NoSpare { at: sentinel });
}

#[test]
fn the_still_linked_line_is_full_twenty_times_then_counted() {
    let full = (1..=1000).filter(|&c| linked_line(c) == Line::Full).count();
    assert_eq!(full, 20);
    assert_eq!(linked_line(0), Line::Quiet);
    assert_eq!(linked_line(1), Line::Full);
    assert_eq!(linked_line(20), Line::Full);
    assert_eq!(linked_line(21), Line::Quiet);
    assert_eq!(linked_line(31), Line::Quiet);
    assert_eq!(linked_line(32), Line::Count);
    assert_eq!(linked_line(64), Line::Count);
    assert_eq!(linked_line(100), Line::Quiet);
}

#[test]
fn the_record_of_a_node() {
    assert_eq!(record_of(0, 1400), Some((0, false)));
    assert_eq!(record_of(0x459, 1400), Some((0x459, false)));
    assert_eq!(record_of(1400, 1400), Some((0, true)));
    assert_eq!(record_of(2799, 1400), Some((1399, true)));
    assert_eq!(record_of(2800, 1400), None);
    assert_eq!(record_of(5, 0), None);
    let mut bytes = [0u8; RECORD];
    bytes[0..2].copy_from_slice(&0x459u16.to_le_bytes());
    bytes[2..4].copy_from_slice(&(0x459u16 + 1400).to_le_bytes());
    bytes[12..14].copy_from_slice(&0x81u16.to_le_bytes());
    bytes[14..16].copy_from_slice(&7u16.to_le_bytes());
    bytes[24] = 2;
    bytes[36..40].copy_from_slice(&3u32.to_le_bytes());
    let r = Record::read(&bytes);
    assert_eq!(
        r,
        Record {
            nodes: [0x459, 0x459 + 1400],
            sizes: [0x81, 7],
            refs: 2,
            handles: 3
        }
    );
    assert_eq!(
        r.text(0x459, false),
        "record 1113 (first buffer): nodes 1113/2513 sizes 129/7 refs 2 handles 3"
    );
    assert_eq!(
        chain_text(&[0xBC_0576, 0xBC_03B5]),
        "title+0xbc0576 < title+0xbc03b5"
    );
    assert_eq!(chain_text(&[]), "none");
}

#[test]
fn the_dump_lists_used_nodes_and_double_names() {
    let mut m = Model::new(4, 1000);
    m.alloc(0, 100).unwrap();
    m.alloc(1, 100).unwrap();
    m.alloc(0, 50).unwrap();
    let text = m.check(|p| dump_text("test", 0x908_F018, &[0xAB, 0x01], p));
    assert!(text.starts_with("veh pool dump (LARP_VEH_FREELIST_GUARD): test\n  globals at title+0x908f018: ab01\n"), "{text}");
    assert!(
        text.contains("nodes=19 first_free=8 head=17 sentinel=18"),
        "{text}"
    );
    assert!(text.contains("is the addr_next of"), "{text}");
    assert!(text.contains("unused nodes not listed"), "{text}");
    assert!(text.contains("\n  0 "), "{text}");
    // A sound pool names no node twice.
    let mut sound = Model::new(4, 1000);
    sound.alloc(0, 100).unwrap();
    assert!(sound.check(|p| named_twice(p, |n| n.addr_next)).is_empty());
    assert!(sound.check(|p| named_twice(p, |n| n.free_next)).is_empty());
}

#[test]
fn switches_and_counts() {
    assert!(on(Some("1"), false));
    assert!(on(Some(" 1 "), false));
    assert!(on(Some("yes"), false));
    assert!(!on(None, false));
    assert!(on(None, true));
    assert!(!on(Some("0"), true));
    assert!(!on(Some("0 "), true));
    assert!(on(Some("2"), true));
    // Both on by default; 0 on the guard turns both off; the free-first
    // rule can be turned off alone, or on alone (it implies the guard).
    assert_eq!(switches(None, None), (true, true));
    assert_eq!(switches(Some("0"), None), (false, false));
    assert_eq!(switches(None, Some("0")), (true, false));
    assert_eq!(switches(Some("0"), Some("1")), (false, true));
    assert_eq!(switches(Some("1"), Some("1")), (true, true));
    assert!(say(1) && say(2) && say(4) && say(1024));
    assert!(!say(3) && !say(5) && !say(0));
}
