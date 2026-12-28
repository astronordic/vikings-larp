use super::*;

const DEPTH: usize = 0x1000;
const OTHER: usize = 0x2000;
const MIP1: [u32; 6] = [1, 1, 0, 1, 0, 1];

/// One title call's twin entries, each from `from` to `to`, as
/// [`Read::texture`] reads them; then the ledger's step and the copies
/// into twins it leaves out. `copied` marks which twin copies actually
/// executed (not gated out by `LARP_TWIN_ASKED_GATE` or skipped).
fn call_with_copied(
    ledger: &mut TwinLedger,
    entries: &[(usize, u32, u32, [u32; 6], u32, bool)],
    copied: &[bool],
) -> Vec<bool> {
    let mut twins = 0;
    let steps: Vec<TwinStep> = entries
        .iter()
        .map(|&(depth, from, to, sub, flags, eligible)| {
            let twin = twin_barrier_actions(from, to, flags).1.map(|into| {
                twins += 1;
                (into, twins - 1)
            });
            TwinStep { depth, colour: depth + 1, eligible, layout: [from, to], sub, flags, twin }
        })
        .collect();
    let mut skip = vec![false; twins];
    ledger.step(&steps, copied, |i, needed| skip[i] = needed.is_none());
    skip
}

fn call(ledger: &mut TwinLedger, entries: &[(usize, u32, u32, [u32; 6], u32, bool)]) -> Vec<bool> {
    let copied = vec![true; entries.len()];
    call_with_copied(ledger, entries, &copied)
}

fn one(ledger: &mut TwinLedger, from: u32, to: u32) -> Vec<bool> {
    call(ledger, &[(DEPTH, from, to, WHOLE, 0, true)])
}

const UAV: u32 = LAYOUT_UNORDERED_ACCESS;
const SRV: u32 = LAYOUT_SHADER_RESOURCE;
const DSR: u32 = LAYOUT_DEPTH_STENCIL_READ;
const DSW: u32 = LAYOUT_DEPTH_STENCIL_WRITE;

#[test]
fn copy_batches_keep_direction_depth_twin_and_planes_apart() {
    let flat = |i| [i, 0, 0, 0, 0, 0];
    let mut copies = Vec::new();
    for into in [true, false] {
        for i in 0..6 {
            copies.push((into, 1, 2, flat(i)));
        }
    }
    let separate = [
        (false, 1, 2, flat(0)), (true, 1, 2, flat(1)),
        (true, 2, 2, flat(2)), (true, 2, 3, flat(3)),
        (true, 4, 5, flat(0)), (true, 4, 5, flat(1)),
    ];
    copies.extend(separate);
    let shape = |depth, a: &i32, b: &i32| (a == b && depth != 4).then_some([3, 2, 1]);
    let mut runs = twin_runs(&copies, true, &[], shape);
    runs.extend(twin_runs(&copies, false, &[], shape));
    runs.sort_unstable_by_key(|(indices, _)| indices.start);
    assert_eq!(runs[..2], [(0..6, WHOLE), (6..12, WHOLE)]);
    for (i, (indices, sub)) in runs[2..].iter().enumerate() {
        assert_eq!(*indices, i + 12..i + 13);
        assert_eq!(*sub, separate[i].3);
    }
    assert_eq!(runs.len(), separate.len() + 2);
    // A clean interior mip must not be copied over by a joined run.
    let partial = twin_runs(&copies[..6], true, &[false, true], shape);
    assert_eq!(partial.as_slice(), &[(0..1, flat(0)), (2..3, flat(2)), (3..6, [0, 3, 1, 1, 0, 1])]);
    let separate = twin_runs(&copies[..6], true, &[], |_, _, _| None);
    assert_eq!(separate.len(), 6);
}

#[test]
fn full_plane_exit_needs_every_mip_slice_and_plane_and_an_unsplit_transition() {
    let shape = [2, 3, 2];
    let r = TextureRecord {
        layout: [UAV, SRV], sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
        access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        resource: DEPTH, sub: [0, 2, 0, 3, 0, 2], flags: 0, _pad: 0,
    };
    assert!(full_plane_pass(shape, &r));
    for sub in [FIRST, [0, 1, 0, 3, 0, 2], [0, 2, 0, 2, 0, 2], [0, 2, 0, 3, 0, 1], [0, 2, 0, 3, 1, 1]] {
        assert!(!full_plane_pass(shape, &TextureRecord { sub, ..r }));
    }
    assert!(!full_plane_pass(shape, &TextureRecord { sync: [SYNC_ALL, SYNC_SPLIT], ..r }));
    assert!(!full_plane_pass(shape, &TextureRecord { flags: BARRIER_FLAG_DISCARD, ..r }));
}

#[test]
fn plane_runs_batch_depth_and_paired_passes_without_extra_subresources() {
    let shape = [3, 2, 2];
    let mut ranges = vec![WHOLE];
    for (p, q) in [(0, 1), (1, 1), (0, 2)] {
        let all = [0, 3, 0, 2, p, q];
        let copies = [0, 1, 2, 3, 4, 5].map(|i| (false, 0, (), [i % 3, 1, i / 3, 1, p, q]));
        assert_eq!(twin_runs(&copies, false, &[], |_, _, _| Some(shape)).as_slice(), &[(0..6, all)]);
        ranges.extend(copies.map(|c| c.3));
        ranges.extend([all, [0, 2, 0, 1, p, q], [1, 2, 1, 1, p, q]]);
    }
    ranges.extend((0..12).map(|i| [i, 0, 0, 0, 0, 0]));
    for &a in &ranges {
        for &b in &ranges {
            if let Some(joined) = join_plane_copies(shape, a, b) {
                assert_eq!(joined == WHOLE, a == WHOLE && b == WHOLE);
                for i in 0..12 {
                    let includes = |sub| subresource_in_range(shape, sub, i);
                    assert_eq!(includes(joined), includes(a) || includes(b), "{a:?}, {b:?} -> {joined:?}");
                }
            }
        }
    }
    assert_eq!(join_plane_copies(shape, WHOLE, WHOLE), Some(WHOLE));
    assert_eq!(join_plane_copies(shape, FIRST, FIRST), Some([0, 1, 0, 1, 0, 1]));
}

#[test]
fn scoped_writes_evict_only_their_own_validated_range() {
    for (layout, access) in [(DSW, ACCESS_DEPTH_STENCIL_WRITE), (LAYOUT_COPY_DEST, ACCESS_COPY_DEST),
        (LAYOUT_RESOLVE_DEST, ACCESS_RESOLVE_DEST)] {
        let r = TextureRecord {
            layout: [SRV, layout], sync: [SYNC_ALL; 2], access: [ACCESS_SHADER_RESOURCE, access],
            resource: DEPTH, sub: MIP1, flags: 0, _pad: 0,
        };
        assert!(ledger_access(&r));
        assert!(!ledger_access(&TextureRecord { access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS], ..r }));
        let mut ledger = TwinLedger::default();
        let all = [0, 2, 0, 1, 0, 1];
        let first = [0, 1, 0, 1, 0, 1];
        call(&mut ledger, &[(DEPTH, UAV, SRV, all, 0, true)]);
        call(&mut ledger, &[(DEPTH, SRV, layout, MIP1, 0, ledger_access(&r))]);
        assert_eq!(call(&mut ledger, &[(DEPTH, SRV, UAV, first, 0, true),
            (DEPTH, layout, UAV, MIP1, 0, true)]), [true, false]);
    }
}

#[test]
fn stencil_batches_keep_plane_identity_holes_and_copy_results() {
    let shape = [3, 2, 2];
    let flat = |i| [i, 0, 0, 0, 0, 0];
    for i in 0..=12 {
        assert_eq!(depth_plane_only(shape, flat(i)), i < 6);
    }
    assert!(depth_plane_only(shape, [0, 3, 0, 2, 0, 1]));
    for bad in [WHOLE, [0, 3, 0, 2, 0, 2], [0, 3, 0, 3, 1, 1], [0, 3, 0, 3, 0, 1]] {
        assert!(!depth_plane_only(shape, bad));
        assert!(join_plane_copies(shape, bad, flat(6)).is_none());
    }
    let all = [0, 3, 0, 2, 1, 1];
    assert!(!depth_plane_only(shape, all));
    assert_eq!(join_plane_copies(shape, all, flat(6)), Some(all));
    assert_eq!(join_plane_copies(shape, flat(6), all), Some(all));
    for into in [true, false] {
        let copies = [6, 7, 8, 9, 10, 11].map(|i| (into, 0, (), flat(i)));
        let (direct, stencil) = batch_twins(copies.len(), true, &[]);
        assert!(!direct && stencil);
        let plan = |skip: &[bool]| twin_runs(&copies, into, skip, |_, _, _| Some(shape));
        assert_eq!(plan(&[]).as_slice(), &[(0..6, all)]);
        if into {
            let runs = plan(&[false, true]);
            assert_eq!(runs.as_slice(), &[(0..1, flat(6)), (2..3, flat(8)), (3..6, [0, 3, 1, 1, 1, 1])]);
        }
    }
    assert!(join_plane_copies(shape, flat(5), flat(6)).is_none());
    assert!(join_plane_copies(shape, [0, 1, 0, 1, 0, 2], flat(7)).is_none());
    assert_eq!(join_plane_copies(shape, flat(7), flat(6)), Some([0, 2, 0, 1, 1, 1]));
}

#[test]
fn fragmented_clean_planes_exclude_exactly_the_proved_edges() {
    for plane in [0, 1] {
        let rect = |i: u32| [i % 3, 1, i / 3, 1, plane, 1];
        let request = TwinStep { depth: DEPTH, colour: OTHER, eligible: true,
            layout: [SRV, UAV], sub: [0, 3, 0, 2, plane, 1], flags: 0, twin: Some((true, 0)) };
        for clean in 0..64 {
            let mut ledger = TwinLedger::default();
            for i in [4, 2, 0, 5, 1, 3] {
                if clean & (1 << i) != 0 {
                    ledger.synced(DEPTH, OTHER, rect(i));
                }
            }
            let needed = ledger.needed(&request);
            assert_eq!(needed.is_none(), clean == 63);
            if let Some(r) = needed {
                assert_eq!(r[4..], [plane, 1]);
                for i in 0..6 {
                    if clean & (1 << i) == 0 {
                        assert!(range_contains(r, rect(i)));
                    }
                }
                for axis in [0, 2] {
                    for edge in [r[axis], r[axis] + r[axis + 1] - 1] {
                        assert!((0..6).any(|i| rect(i)[axis] == edge && clean & (1 << i) == 0));
                    }
                }
            }
        }
    }
}

#[test]
fn direct_copies_join_only_complete_valid_one_plane_rectangles() {
    let shape = [3, 2, 1];
    let flat = |i| [i, 0, 0, 0, 0, 0];
    let row = |s| [0, 3, s, 1, 0, 1];
    assert_eq!(direct_range(shape, flat(4)), Some([1, 1, 1, 1, 0, 1]));
    assert_eq!(join_direct_copies(shape, row(0), row(1)), Some(WHOLE));
    assert_eq!(join_direct_copies(shape, flat(0), flat(1)), Some([0, 2, 0, 1, 0, 1]));
    assert_eq!(join_direct_copies(shape, flat(0), flat(3)), Some([0, 1, 0, 2, 0, 1]));
    for (a, b) in [(0, 0), (0, 2), (1, 0), (2, 3), (1, 5), (5, 6)] {
        assert_eq!(join_direct_copies(shape, flat(a), flat(b)), None);
    }
    for bad in [flat(6), [0, 1, 0, 0, 0, 1], [1, u32::MAX, 0, 1, 0, 1],
        [0, 1, 1, u32::MAX, 0, 1], [0, 1, 0, 1, 1, 1], [0, 1, 0, 1, 0, 2]] {
        assert_eq!(direct_range(shape, bad), None);
    }
    for shape in [[0, 1, 1], [1, 0, 1], [3, 2, 2], [u32::MAX, 2, 1]] {
        assert_eq!(direct_range(shape, WHOLE), None);
        assert_eq!(join_direct_copies(shape, row(0), row(1)), None);
    }
}

#[test]
fn host_can_reject_a_clean_corner_before_copying_the_rest() {
    let shape = [2, 2, 1];
    let copies = [0, 1, 2, 3].map(|i| (false, 0, (), [i, 0, 0, 0, 0, 0]));
    let plan = |ledger| {
        let (batch, _) = batch_twins(copies.len(), ledger, &[]);
        twin_runs(&copies, false, &[], |_, _, _| batch.then_some(shape))
    };
    assert_eq!(plan(false).as_slice(), &[(0..4, WHOLE)]);
    let runs = plan(true);
    assert_eq!(runs.len(), 4);
    let known = direct_range(shape, FIRST).unwrap();
    let remaining: Vec<_> = runs.iter().filter_map(|&(_, sub)| {
        let range = direct_range(shape, sub).unwrap();
        (!range_contains(known, range)).then_some(range)
    }).collect();
    assert_eq!(remaining, [MIP1, [0, 1, 1, 1, 0, 1], [1, 1, 1, 1, 0, 1]]);
}

#[test]
fn stencil_proof_requires_a_real_colour_copy_and_excludes_depth_draws() {
    let shape = [4, 2, 2];
    let stencil = [0, 4, 0, 2, 1, 1];
    for plane in [true, false] {
        for sub in [WHOLE, stencil, [0, 4, 0, 2, 0, 2]] {
            assert_eq!(ledger_range(shape, sub, true, plane), Some(stencil));
        }
        for sub in [MIP1, FIRST, [7, 0, 0, 0, 0, 0], [16, 0, 0, 0, 0, 0],
            [0, 4, 0, 2, 1, 2], [0, 4, 0, 0, 1, 1], [1, u32::MAX, 0, 1, 1, 1]] {
            assert_eq!(ledger_range(shape, sub, true, plane), None);
        }
        for bad in [[0, 1, 2], [1, 0, 2], [1, 1, 1], [u32::MAX, 2, 2]] {
            assert_eq!(ledger_range(bad, WHOLE, true, plane), None);
        }
    }
    assert_eq!(ledger_range([1, 1, 1], WHOLE, false, true), None);
    for copied in [false, true] {
        let mut ledger = TwinLedger::default();
        let sub = ledger_range(shape, WHOLE, true, true).unwrap();
        let out = (DEPTH, UAV, SRV, sub, 0, true);
        assert_eq!(call_with_copied(&mut ledger, &[out], &[copied]), [false]);
        assert_eq!(call(&mut ledger, &[(DEPTH, SRV, UAV, stencil, 0, true)]), [copied]);
        assert_eq!(call(&mut ledger, &[out]), [false]);
        call(&mut ledger, &[(DEPTH, SRV, DSR, MIP1, 0, false)]);
        assert_eq!(call(&mut ledger, &[(DEPTH, DSR, UAV, stencil, 0, true)]), [false]);
    }
    for index in 8..16 {
        let sub = ledger_range(shape, [index, 0, 0, 0, 0, 0], true, true).unwrap();
        assert_eq!(sub, [index % 4, 1, index / 4 - 2, 1, 1, 1]);
        let mut ledger = TwinLedger::default();
        call(&mut ledger, &[(DEPTH, UAV, SRV, sub, 0, true)]);
        assert!(!ledger.covers_pair(DEPTH, DEPTH + 1, stencil));
        assert_eq!(call(&mut ledger, &[(DEPTH, SRV, UAV, sub, 0, true)]), [true]);
    }
}

#[test]
fn legacy_common_access_still_needs_known_read_layouts_and_full_sync() {
    let mut r = TextureRecord {
        layout: [UAV, SRV], sync: [SYNC_ALL; 2], access: [ACCESS_COMMON; 2],
        resource: DEPTH, sub: WHOLE, flags: 0, _pad: 0,
    };
    for layout in [SRV, DSR, LAYOUT_COPY_SOURCE, LAYOUT_RESOLVE_SOURCE] {
        r.layout = [layout, UAV];
        assert!(ledger_access(&r));
    }
    for layout in [LAYOUT_COMMON, DSW, LAYOUT_GENERIC_READ, LAYOUT_COPY_DEST, LAYOUT_UNDEFINED] {
        r.layout = [UAV, layout];
        assert!(!ledger_access(&r));
    }
    r.layout = [UAV, SRV];
    r.sync[0] = SYNC_COMPUTE_SHADING;
    assert!(!ledger_access(&r));
}

#[test]
fn upload_trims_only_complete_edges_and_invalidates_the_original_request() {
    let shape = [4, 3, 1];
    let all = direct_range(shape, WHOLE).unwrap();
    for (clean, expected) in [
        ([0, 1, 0, 3, 0, 1], [1, 3, 0, 3, 0, 1]),
        ([3, 1, 0, 3, 0, 1], [0, 3, 0, 3, 0, 1]),
        ([0, 4, 0, 2, 0, 1], [0, 4, 2, 1, 0, 1]),
        ([0, 4, 1, 2, 0, 1], [0, 4, 0, 1, 0, 1]),
        (MIP1, all), ([1, 2, 0, 3, 0, 1], all),
    ] {
        let mut ledger = TwinLedger::default();
        call(&mut ledger, &[(DEPTH, UAV, SRV, clean, 0, true)]);
        let step = TwinStep { depth: DEPTH, colour: DEPTH + 1, eligible: true,
            layout: [SRV, UAV], sub: all, flags: 0, twin: Some((true, 0)) };
        let mut upload = Some(all);
        ledger.step(&[step], &[], |i, needed| { assert_eq!(i, 0); upload = needed; });
        assert_eq!(upload, Some(expected));
        assert!(ledger.clean.is_empty());
    }
}

#[test]
fn direct_proof_subtraction_matches_every_mip_and_slice() {
    let shape = [4, 3, 1];
    let all = direct_range(shape, WHOLE).unwrap();
    for m in 0..4 {
        for n in 1..=4 - m {
            for s in 0..3 {
                for k in 1..=3 - s {
                    let mut ledger = TwinLedger::default();
                    let write = [m, n, s, k, 0, 1];
                    call(&mut ledger, &[(DEPTH, UAV, SRV, all, 0, true)]);
                    assert_eq!(call(&mut ledger, &[(DEPTH, SRV, UAV, write, 0, true)]), [true]);
                    for i in 0..12 {
                        let sub = direct_range(shape, [i, 0, 0, 0, 0, 0]).unwrap();
                        let touched = (m..m + n).contains(&(i % 4)) && (s..s + k).contains(&(i / 4));
                        assert_eq!(ledger.covers_pair(DEPTH, DEPTH + 1, sub), !touched);
                    }
                    assert!(!ledger.covers_pair(DEPTH, DEPTH + 1, all));
                }
            }
        }
    }
}

#[test]
fn disjoint_entries_keep_independent_results_and_reject_ambiguous_batches() {
    let mip = |i| [i, 1, 0, 1, 0, 1];
    let out = |i| (DEPTH, UAV, SRV, mip(i), 0, true);
    let into = |i| (DEPTH, SRV, UAV, mip(i), 0, true);
    let mut ledger = TwinLedger::default();
    call_with_copied(&mut ledger, &[out(0), out(1), out(2)], &[true, false, true]);
    assert_eq!(call(&mut ledger, &[into(0), into(1), into(2)]), [true, false, true]);
    call(&mut ledger, &[out(0), out(1), out(2)]);
    assert!(ledger.covers_pair(DEPTH, DEPTH + 1, [0, 3, 0, 1, 0, 1]));
    assert_eq!(call(&mut ledger, &[into(0), into(1), into(1)]), [false; 3]);
    assert!(ledger.clean.is_empty());
    call(&mut ledger, &[out(0), out(1)]);
    assert_eq!(call(&mut ledger, &[into(0), (DEPTH, SRV, DSR, mip(1), 0, false)]), [false]);
    assert!(ledger.clean.is_empty());
    call(&mut ledger, &[out(0), out(1)]);
    assert_eq!(call(&mut ledger, &[into(0), out(1)]), [true, false]);
    assert_eq!(call(&mut ledger, &[into(0), into(1)]), [false, true]);
}

#[test]
fn ledger_requires_the_same_colour_and_a_contained_range() {
    let mut ledger = TwinLedger::default();
    let shape = [4, 4, 1];
    ledger.synced(DEPTH, OTHER, [1, 2, 1, 2, 0, 1]);
    for i in 0..16 {
        let range = direct_range(shape, [i, 0, 0, 0, 0, 0]).unwrap();
        assert_eq!(ledger.covers_pair(DEPTH, OTHER, range), matches!(i, 5 | 6 | 9 | 10));
        assert!(!ledger.covers_pair(DEPTH, OTHER + 1, range));
    }
    assert!(!ledger.covers_pair(DEPTH, OTHER, WHOLE));
    assert!(!ledger.covers_pair(DEPTH, OTHER, [1, 2, 1, 2, 1, 1]));
    assert_eq!(one(&mut ledger, SRV, UAV), [false]);
}

#[test]
fn out_of_band_writes_and_list_reset_break_even_whole_proofs() {
    for (id, epoch, uses) in [(2, 7, 9), (1, 8, 9), (1, 7, 10), (1, 8, 10)] {
        let mut list = ListLedger::default();
        list.begin(1, 7, 9);
        one(&mut list.twins, UAV, SRV);
        list.begin(id, epoch, uses);
        assert_eq!(one(&mut list.twins, SRV, UAV), [false]);
    }
    let mut list = ListLedger::default();
    list.begin(1, 7, 9);
    one(&mut list.twins, UAV, SRV);
    list.begin(1, 7, 9);
    assert_eq!(one(&mut list.twins, SRV, UAV), [true]);
}

#[test]
fn write_capable_before_layout_or_access_never_reuses_a_proof() {
    for from in [DSW, LAYOUT_RENDER_TARGET, LAYOUT_COPY_DEST, LAYOUT_RESOLVE_DEST, LAYOUT_COMMON,
        18, 23, 24, 29, 0x7447] {
        let mut ledger = TwinLedger::default();
        one(&mut ledger, UAV, SRV);
        assert_eq!(one(&mut ledger, from, UAV), [false]);
        one(&mut ledger, UAV, SRV);
        one(&mut ledger, from, DSR);
        assert_eq!(one(&mut ledger, DSR, UAV), [false]);
    }
    let mut record = TextureRecord {
        layout: [SRV, UAV], sync: [SYNC_COMPUTE_SHADING; 2],
        access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
        resource: DEPTH, sub: WHOLE, flags: 0, _pad: 0,
    };
    assert!(ledger_access(&record));
    for access in [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_RENDER_TARGET, ACCESS_COPY_DEST,
        ACCESS_RESOLVE_DEST, ACCESS_UNORDERED_ACCESS, ACCESS_NO_ACCESS, ACCESS_COMMON, 0x4000_0000] {
        record.access[0] = access;
        assert!(!ledger_access(&record));
    }
    record.access[0] = ACCESS_SHADER_RESOURCE;
    record.sync[1] = SYNC_SPLIT;
    assert!(!ledger_access(&record));
    record.sync[1] = SYNC_COMPUTE_SHADING;
    record.flags = BARRIER_FLAG_DISCARD;
    assert!(!ledger_access(&record));
}

#[test]
fn compute_downgrade_to_common_does_not_prove_a_read_only_pair() {
    for (compute, to, skip) in [(false, DSR, true), (true, DSR, false), (true, SRV, true)] {
        let mut read = Read::default();
        read.twin_steps.push(TwinStep {
            depth: DEPTH, colour: DEPTH + 1, eligible: true, layout: [UAV, to],
            sub: WHOLE, flags: 0, twin: Some((false, 0)),
        });
        read.prepare_for_list(compute);
        let mut ledger = TwinLedger::default();
        ledger.step(&read.twin_steps, &[true], |_, _| panic!("outgoing copy"));
        assert_eq!(one(&mut ledger, to, UAV), [skip]);
    }
}

#[test]
fn discards_end_only_their_own_pairs_proofs_where_memory_is_their_own() {
    // Nothing discarded: every proof stands.
    for (versioned, pooled) in [(false, false), (true, false), (true, true)] {
        assert_eq!(twin_discard_scope(0, versioned, pooled), TwinDiscard::Untouched);
    }
    // Per-pair proofs and memory of its own: only the discarded
    // textures' pairs are forgotten.
    assert_eq!(twin_discard_scope(1, true, false), TwinDiscard::Named);
    assert_eq!(twin_discard_scope(3, true, false), TwinDiscard::Named);
    // An alias-pooled texture may share memory with a depth texture or
    // twin; without per-pair proofs there is no narrower scope: all.
    assert_eq!(twin_discard_scope(1, true, true), TwinDiscard::Every);
    assert_eq!(twin_discard_scope(1, false, false), TwinDiscard::Every);
    assert_eq!(twin_discard_scope(2, false, true), TwinDiscard::Every);
}

#[test]
fn copy_into_twin_comes_back_after_each_kind_of_depth_write() {
    // Each layout the depth texture is written in (a depth target or
    // clear, a copy's or resolve's destination, COMMON) and a discard
    // in a read layout end the proof: the next copy in runs.
    for (to, flags) in [
        (DSW, 0),
        (LAYOUT_COPY_DEST, 0),
        (LAYOUT_RESOLVE_DEST, 0),
        (LAYOUT_COMMON, 0),
        (LAYOUT_RENDER_TARGET, 0),
        (SRV, BARRIER_FLAG_DISCARD),
    ] {
        let mut ledger = TwinLedger::default();
        assert_eq!(one(&mut ledger, UAV, SRV), [false]);
        assert_eq!(one(&mut ledger, SRV, UAV), [true], "clean: the copy in is left out");
        assert_eq!(one(&mut ledger, UAV, SRV), [false]);
        call(&mut ledger, &[(DEPTH, SRV, to, WHOLE, flags, true)]);
        assert!(!ledger.covers_pair(DEPTH, DEPTH + 1, WHOLE), "-> {to} flags {flags}");
        assert_eq!(one(&mut ledger, to, UAV), [false], "written: the copy in runs ({to})");
    }
}

#[test]
fn pairs_are_tracked_apart_and_stencil_ranges_prove_nothing() {
    let mut ledger = TwinLedger::default();
    // Two depth textures proved; a write to one leaves the other's proof.
    call(&mut ledger, &[(DEPTH, UAV, SRV, WHOLE, 0, true), (OTHER, UAV, SRV, WHOLE, 0, true)]);
    call(&mut ledger, &[(OTHER, SRV, DSW, WHOLE, 0, true)]);
    assert!(ledger.covers_pair(DEPTH, DEPTH + 1, WHOLE));
    assert!(!ledger.covers_pair(OTHER, OTHER + 1, WHOLE));
    assert_eq!(
        call(&mut ledger, &[(DEPTH, SRV, UAV, WHOLE, 0, true), (OTHER, DSW, UAV, WHOLE, 0, true)]),
        [true, false]
    );
    // A stencil plane's twin copied through a buffer: a range of it is
    // no proof (`Twin::copies_keep_pair`), only the whole texture.
    let mut ledger = TwinLedger::default();
    call(&mut ledger, &[(DEPTH, UAV, SRV, MIP1, 0, false)]);
    assert!(!ledger.covers_pair(DEPTH, DEPTH + 1, MIP1));
    assert_eq!(call(&mut ledger, &[(DEPTH, SRV, UAV, MIP1, 0, false)]), [false]);
    call(&mut ledger, &[(DEPTH, UAV, SRV, WHOLE, 0, true)]);
    assert_eq!(call(&mut ledger, &[(DEPTH, SRV, UAV, WHOLE, 0, true)]), [true]);
}

#[test]
fn copy_into_twin_left_out_only_behind_read_only_layouts_since_the_copy_out() {
    let mut ledger = TwinLedger::default();
    // The first copy in: nothing proved.
    assert_eq!(one(&mut ledger, DSW, UAV), [false]);
    // Out of UAV into a read layout: the copy out (never left out)
    // proves the pair.
    assert_eq!(one(&mut ledger, UAV, SRV), [false]);
    assert!(ledger.covers_pair(DEPTH, DEPTH + 1, WHOLE));
    // Read layouts only (a depth test that reads, copies out): kept.
    assert!(one(&mut ledger, SRV, DSR).is_empty());
    assert!(one(&mut ledger, DSR, LAYOUT_COPY_SOURCE).is_empty());
    assert!(one(&mut ledger, LAYOUT_COPY_SOURCE, 21).is_empty());
    // Back into UAV: the copy in would copy what the twin holds.
    assert_eq!(one(&mut ledger, 21, UAV), [true]);
    // In UAV the shaders write the twin: forgotten.
    assert!(!ledger.covers_pair(DEPTH, DEPTH + 1, WHOLE));
    // Out (copied, proved), written as depth, back in: copied.
    assert_eq!(one(&mut ledger, UAV, SRV), [false]);
    assert!(one(&mut ledger, SRV, DSW).is_empty());
    assert_eq!(one(&mut ledger, DSW, UAV), [false]);
}

#[test]
fn any_layout_that_may_write_or_discard_forgets_the_texture() {
    for (from, to, flags) in [
        (SRV, DSW, 0),
        (SRV, LAYOUT_COMMON, 0),
        (SRV, 18, 0),
        (SRV, 24, 0),
        (SRV, LAYOUT_COPY_DEST, 0),
        (SRV, LAYOUT_RENDER_TARGET, 0),
        (SRV, LAYOUT_RESOLVE_DEST, 0),
        (SRV, LAYOUT_UNDEFINED, 0),
        (LAYOUT_UNDEFINED, SRV, 0),
        (SRV, DSR, BARRIER_FLAG_DISCARD),
        (SRV, 0x7777, 0),
    ] {
        let mut ledger = TwinLedger::default();
        one(&mut ledger, UAV, SRV);
        assert!(ledger.covers_pair(DEPTH, DEPTH + 1, WHOLE));
        call(&mut ledger, &[(DEPTH, from, to, WHOLE, flags, true)]);
        assert!(!ledger.covers_pair(DEPTH, DEPTH + 1, WHOLE), "{from} -> {to} flags {flags} must forget");
        assert_eq!(one(&mut ledger, SRV, UAV), [false]);
    }
    // A copy out into a layout that writes proves nothing.
    let mut ledger = TwinLedger::default();
    one(&mut ledger, UAV, DSW);
    assert_eq!(one(&mut ledger, DSW, UAV), [false]);
    // A discarded copy out is no copy, and forgets.
    let mut ledger = TwinLedger::default();
    one(&mut ledger, UAV, SRV);
    call(&mut ledger, &[(DEPTH, UAV, SRV, WHOLE, BARRIER_FLAG_DISCARD, true)]);
    assert_eq!(one(&mut ledger, SRV, UAV), [false]);
}

#[test]
fn ranges_twice_named_and_unproved_twins_never_skip() {
    // A range is covered by itself or by the whole texture, not the
    // other way; other textures are their own.
    let mut ledger = TwinLedger::default();
    call(&mut ledger, &[(DEPTH, UAV, SRV, MIP1, 0, true)]);
    assert_eq!(one(&mut ledger, SRV, UAV), [false]);
    let mut ledger = TwinLedger::default();
    one(&mut ledger, UAV, SRV);
    call(&mut ledger, &[(OTHER, SRV, DSW, WHOLE, 0, true)]);
    assert_eq!(call(&mut ledger, &[(DEPTH, SRV, UAV, MIP1, 0, true)]), [true]);
    // Overlapping entries for the texture in one call: no skip, forgotten.
    let mut ledger = TwinLedger::default();
    one(&mut ledger, UAV, SRV);
    let skip = call(&mut ledger, &[(DEPTH, SRV, UAV, MIP1, 0, true), (DEPTH, SRV, DSR, MIP1, 0, true)]);
    assert_eq!(skip, [false]);
    assert!(!ledger.covers_pair(DEPTH, DEPTH + 1, MIP1));
    // A twin whose copies of the range may not run (a stencil plane's
    // range) proves nothing and forgets.
    let mut ledger = TwinLedger::default();
    call(&mut ledger, &[(DEPTH, UAV, SRV, MIP1, 0, false)]);
    assert_eq!(call(&mut ledger, &[(DEPTH, SRV, UAV, MIP1, 0, false)]), [false]);
    one(&mut ledger, UAV, SRV);
    call(&mut ledger, &[(DEPTH, SRV, DSR, MIP1, 0, false)]);
    assert_eq!(one(&mut ledger, DSR, UAV), [false]);
}

#[test]
fn discards_end_the_ledgers_proofs_as_they_end_the_hosts() {
    let proved = || {
        let mut ledger = TwinLedger::default();
        call(&mut ledger, &[(DEPTH, UAV, SRV, WHOLE, 0, true), (OTHER, UAV, SRV, WHOLE, 0, true)]);
        assert!(ledger.covers_pair(DEPTH, DEPTH + 1, WHOLE) && ledger.covers_pair(OTHER, OTHER + 1, WHOLE));
        ledger
    };
    // A call discarding nothing keeps every proof.
    let mut ledger = proved();
    ledger.discards(&[], twin_discard_scope(0, true, false));
    assert!(ledger.covers_pair(DEPTH, DEPTH + 1, WHOLE) && ledger.covers_pair(OTHER, OTHER + 1, WHOLE));
    // A texture of memory of its own: only its own proof ends (here an
    // unrelated texture: none).
    let mut ledger = proved();
    ledger.discards(&[0x9000], twin_discard_scope(1, true, false));
    assert!(ledger.covers_pair(DEPTH, DEPTH + 1, WHOLE) && ledger.covers_pair(OTHER, OTHER + 1, WHOLE));
    ledger.discards(&[DEPTH], twin_discard_scope(1, true, false));
    assert!(!ledger.covers_pair(DEPTH, DEPTH + 1, WHOLE) && ledger.covers_pair(OTHER, OTHER + 1, WHOLE));
    // An alias-pooled texture of another call (no twin named), or no
    // per-pair proofs: it may share a depth texture's memory, so every
    // proof ends and the next copy into each twin runs.
    for (versioned, pooled) in [(true, true), (false, false)] {
        let mut ledger = proved();
        ledger.discards(&[0x9000], twin_discard_scope(1, versioned, pooled));
        assert!(ledger.clean.is_empty(), "versioned {versioned} pooled {pooled}");
        assert_eq!(
            call(&mut ledger, &[(DEPTH, SRV, UAV, WHOLE, 0, true), (OTHER, SRV, UAV, WHOLE, 0, true)]),
            [false, false]
        );
    }
}

#[test]
fn repeated_depth_twin_round_trips_skip_only_behind_read_only_layouts() {
    // The pattern the zone counts: a depth texture into UAV and back to
    // be read, several times in one list. Each round trip after the
    // first copy out skips its copy in while the texture was only read
    // between; a depth write in between brings the copy back.
    let mut ledger = TwinLedger::default();
    assert_eq!(one(&mut ledger, DSW, UAV), [false]);
    let mut skipped = 0;
    for _ in 0..4 {
        assert_eq!(one(&mut ledger, UAV, SRV), [false], "the copy out is never left out");
        assert!(one(&mut ledger, SRV, DSR).is_empty());
        let skip = one(&mut ledger, DSR, UAV);
        skipped += usize::from(skip == [true]);
    }
    assert_eq!(skipped, 4);
    assert_eq!(one(&mut ledger, UAV, SRV), [false]);
    assert!(one(&mut ledger, SRV, DSW).is_empty());
    assert_eq!(one(&mut ledger, DSW, UAV), [false]);
}

#[test]
fn gated_twin_out_never_marks_pair_clean_while_executed_twin_out_does() {
    // LARP_TWIN_ASKED_GATE skipped twin_out (`copied = false`): the pair
    // must NOT be marked clean, so once a UAV is created later the next
    // SRV -> UAV (`twin_in`) still executes.
    let mut ledger = TwinLedger::default();
    assert_eq!(call_with_copied(&mut ledger, &[(DEPTH, UAV, SRV, WHOLE, 0, true)], &[false]), [false]);
    assert!(!ledger.covers_pair(DEPTH, DEPTH + 1, WHOLE));
    assert!(one(&mut ledger, SRV, DSR).is_empty());
    assert_eq!(one(&mut ledger, DSR, UAV), [false]);

    // Once the twin is asked and twin_out actually runs (`copied = true`),
    // read-only barriers keep the proof and the next twin_in is skipped.
    assert_eq!(call_with_copied(&mut ledger, &[(DEPTH, UAV, SRV, WHOLE, 0, true)], &[true]), [false]);
    assert!(ledger.covers_pair(DEPTH, DEPTH + 1, WHOLE));
    assert!(one(&mut ledger, SRV, DSR).is_empty());
    assert_eq!(one(&mut ledger, DSR, UAV), [true]);
    assert!(!ledger.covers_pair(DEPTH, DEPTH + 1, WHOLE));

    // Mixed batch: only the texture whose colour twin_out actually copied
    // is marked clean; the gated-out texture stays dirty.
    let mut ledger = TwinLedger::default();
    assert_eq!(
        call_with_copied(
            &mut ledger,
            &[(DEPTH, UAV, SRV, WHOLE, 0, true), (OTHER, UAV, SRV, WHOLE, 0, true)],
            &[true, false],
        ),
        [false, false]
    );
    assert!(ledger.covers_pair(DEPTH, DEPTH + 1, WHOLE));
    assert!(!ledger.covers_pair(OTHER, OTHER + 1, WHOLE));
    assert_eq!(
        call_with_copied(
            &mut ledger,
            &[(DEPTH, SRV, UAV, WHOLE, 0, true), (OTHER, SRV, UAV, WHOLE, 0, true)],
            &[false, true],
        ),
        [true, false]
    );
}

#[test]
fn twin_in_never_marks_pair_clean_whether_executed_or_gated() {
    for copied in [false, true] {
        let mut ledger = TwinLedger::default();
        assert_eq!(call_with_copied(&mut ledger, &[(DEPTH, SRV, UAV, WHOLE, 0, true)], &[copied]), [false]);
        assert!(!ledger.covers_pair(DEPTH, DEPTH + 1, WHOLE));
        // Even a repeated SRV -> UAV must not skip after entering UAV.
        assert_eq!(call_with_copied(&mut ledger, &[(DEPTH, SRV, UAV, WHOLE, 0, true)], &[copied]), [false]);
    }
}

#[test]
fn list_ledger_clear_drops_proofs_and_identity() {
    let mut list = ListLedger::default();
    list.begin(4, 10, 20);
    one(&mut list.twins, UAV, SRV);
    assert!(list.twins.covers_pair(DEPTH, DEPTH + 1, WHOLE));
    list.clear();
    assert!(!list.twins.covers_pair(DEPTH, DEPTH + 1, WHOLE));
    assert_eq!((list.id, list.epoch, list.uses), (0, 0, 0));
}

/// The copy out of the twin in a call that moves the list's epoch
/// `7 -> 8`, as `title_groups` leaves the ledger behind it.
fn proved_at_eight() -> ListLedger {
    let mut list = ListLedger::default();
    list.begin(1, 7, 9);
    list.epoch = 8;
    one(&mut list.twins, UAV, SRV);
    list
}

#[test]
fn barrier_only_calls_carry_the_proof_to_the_next_copy_in() {
    let mut list = proved_at_eight();
    // Unrelated title barriers, a pipeline sync, a legacy UAV wait.
    for epoch in 8..12 {
        list.carry(1, epoch, epoch + 1, 9);
    }
    list.begin(1, 12, 9);
    assert_eq!(one(&mut list.twins, SRV, UAV), [true], "the copy into the twin is left out");
    // The proof ends where shaders may write the twin.
    list.epoch = 13;
    list.carry(1, 13, 14, 9);
    list.begin(1, 14, 9);
    assert_eq!(one(&mut list.twins, SRV, UAV), [false]);
}

#[test]
fn any_writer_between_barrier_calls_still_ends_the_proof() {
    // A copy, clear, resolve, storing dispatch or buffer-writing draw
    // bumps the epoch without a carry: a later barrier's carry starts
    // from a stale epoch and cannot revive the proof.
    let mut list = proved_at_eight();
    list.carry(1, 8, 9, 9);
    list.carry(1, 10, 11, 9);
    list.begin(1, 11, 9);
    assert_eq!(one(&mut list.twins, SRV, UAV), [false]);
    // A writer right ahead of the call naming the pair.
    let mut list = proved_at_eight();
    list.begin(1, 9, 9);
    assert_eq!(one(&mut list.twins, SRV, UAV), [false]);
}

#[test]
fn a_carry_never_crosses_a_use_change_or_another_list() {
    // A changed use (a writable depth target, a UAV bound) or another
    // recording of the list (reset, new id) leaves the ledger stale.
    for (id, uses) in [(1, 10), (2, 9), (2, 10)] {
        let mut list = proved_at_eight();
        list.carry(id, 8, 9, uses);
        assert_eq!(list.epoch, 8, "id {id} uses {uses}: nothing carried");
        list.begin(id, 9, uses);
        assert_eq!(one(&mut list.twins, SRV, UAV), [false], "id {id} uses {uses}");
    }
    // A carry on a cleared ledger proves nothing.
    let mut list = proved_at_eight();
    list.clear();
    list.carry(0, 0, 1, 0);
    list.begin(0, 1, 0);
    assert_eq!(one(&mut list.twins, SRV, UAV), [false]);
}

#[test]
fn carried_proofs_still_end_at_write_layouts_and_discards() {
    // A barrier call naming the texture goes through the ledger's step,
    // never a carry: a write-capable layout ends the proof on the spot.
    let mut list = proved_at_eight();
    list.carry(1, 8, 9, 9);
    list.begin(1, 9, 9);
    one(&mut list.twins, SRV, DSW);
    one(&mut list.twins, DSW, SRV);
    assert_eq!(one(&mut list.twins, SRV, UAV), [false]);
    for scope in [TwinDiscard::Named, TwinDiscard::Every] {
        let mut list = proved_at_eight();
        list.carry(1, 8, 9, 9);
        list.begin(1, 9, 9);
        list.twins.discards(&[DEPTH], scope);
        assert_eq!(one(&mut list.twins, SRV, UAV), [false], "{scope:?}");
    }
}

#[test]
fn collapse_never_drops_a_repeated_split_half() {
    let begin = texture([SYNC_PIXEL_SHADING, SYNC_SPLIT], [ACCESS_SHADER_RESOURCE; 2], [LAYOUT_GENERIC_READ; 2], 0);
    assert!(begin.ordering_boundary());
    assert!(!repeats_earlier(&[begin, begin], 1));
    let end = texture([SYNC_SPLIT, SYNC_PIXEL_SHADING], [ACCESS_SHADER_RESOURCE; 2], [LAYOUT_GENERIC_READ; 2], 0);
    assert!(!repeats_earlier(&[end, end], 1));
    // NO_ACCESS repeats are boundaries too.
    let none = texture([SYNC_PIXEL_SHADING; 2], [ACCESS_NO_ACCESS; 2], [LAYOUT_GENERIC_READ; 2], 0);
    assert!(!repeats_earlier(&[none, none], 1));
    let (mut g, mut t) = (vec![], vec![begin, begin, end, end]);
    assert_eq!(refine_call(&mut g, &mut t, true, true), [0, 0]);
    assert_eq!(t.len(), 4, "every split half stays, deep or collapsed");
    // An ordinary exact repeat still collapses.
    let read = texture([SYNC_PIXEL_SHADING; 2], [ACCESS_SHADER_RESOURCE; 2], [LAYOUT_GENERIC_READ, SRV], 0);
    let stay = texture([SYNC_COMPUTE_SHADING; 2], [ACCESS_UNORDERED_ACCESS; 2], [UAV; 2], 0);
    assert!(!repeats_earlier(&[read, read], 1), "a layout change is no repeat");
    assert!(repeats_earlier(&[stay, stay], 1));
}

#[test]
fn deep_barriers_never_leave_out_a_depth_twin_entry() {
    // Every entry that copies between a depth texture and its twin
    // changes the host layout or names any access on the twin's side
    // (COMMON): deep and collapse leave it in place.
    for (from, to) in [(SRV, UAV), (DSR, UAV), (UAV, SRV), (UAV, DSR), (LAYOUT_COMMON, UAV), (UAV, LAYOUT_COMMON)] {
        assert!(twin_barrier_actions(from, to, 0).1.is_some(), "{from} -> {to}");
        let [before, after] = [from, to].map(|layout| {
            side(layout, if unordered_layout(layout) { ACCESS_UNORDERED_ACCESS } else { ACCESS_SHADER_RESOURCE }, SYNC_COMPUTE_SHADING, true)
        });
        let entry = Texture {
            sync: [before.2, after.2],
            access: [before.1, after.1],
            layout: [before.0, after.0],
            resource: 0x40 as *mut _,
            sub: WHOLE,
            flags: 0,
        };
        assert!(!texture_orders_nothing(&entry), "{from} -> {to}");
        let (mut g, mut t) = (vec![], vec![entry, entry]);
        refine_call(&mut g, &mut t, true, false);
        assert_eq!(t.len(), 2);
    }
}

#[test]
fn the_ledger_starts_over_past_its_pairs() {
    let mut ledger = TwinLedger::default();
    for depth in 0..LEDGER_PAIRS {
        ledger.synced(depth, depth + 1, WHOLE);
    }
    assert!(ledger.covers_pair(0, 0 + 1, WHOLE));
    ledger.synced(LEDGER_PAIRS, LEDGER_PAIRS + 1, WHOLE);
    assert!(!ledger.covers_pair(0, 0 + 1, WHOLE));
    assert!(ledger.covers_pair(LEDGER_PAIRS, LEDGER_PAIRS + 1, WHOLE));
    ledger.synced(LEDGER_PAIRS, LEDGER_PAIRS + 1, MIP1);
    assert_eq!(ledger.clean.len(), 1, "a covered range adds nothing");
}

fn texture(sync: [u32; 2], access: [u32; 2], layout: [u32; 2], flags: u32) -> Texture {
    Texture { sync, access, layout, resource: 0x40 as *mut _, sub: WHOLE, flags }
}

#[test]
fn only_one_stage_read_to_read_barriers_order_nothing() {
    let read = [ACCESS_SHADER_RESOURCE; 2];
    let generic = [LAYOUT_GENERIC_READ; 2];
    for stage in [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_DEPTH_STENCIL, SYNC_VERTEX_SHADING] {
        assert!(texture_orders_nothing(&texture([stage; 2], read, generic, 0)));
        assert!(orders_nothing([stage; 2], [ACCESS_CONSTANT_BUFFER, ACCESS_SHADER_RESOURCE]));
    }
    assert!(texture_orders_nothing(&texture([SYNC_DEPTH_STENCIL; 2], [ACCESS_DEPTH_STENCIL_READ; 2], [DSR; 2], 0)));
    // Two stages chain one's work to the other's; aggregates and
    // several stages may be reached by a later wait in part.
    for sync in [
        [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
        [SYNC_PIXEL_SHADING | SYNC_COPY; 2],
        [SYNC_ALL_SHADING; 2],
        [SYNC_ALL; 2],
        [SYNC_DRAW; 2],
        [0x2000; 2],
        [SYNC_NONE; 2],
        [SYNC_PIXEL_SHADING | SYNC_SPLIT; 2],
    ] {
        assert!(!orders_nothing(sync, read), "{sync:?}");
    }
    // Writes, any access and no access order.
    for access in [
        [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
        [ACCESS_UNORDERED_ACCESS; 2],
        [ACCESS_COMMON; 2],
        [ACCESS_NO_ACCESS; 2],
        [ACCESS_COPY_DEST; 2],
        [ACCESS_SHADER_RESOURCE, ACCESS_DEPTH_STENCIL_WRITE],
    ] {
        assert!(!orders_nothing([SYNC_PIXEL_SHADING; 2], access), "{access:?}");
    }
    // A layout change, UNDEFINED, a discard: kept.
    assert!(!texture_orders_nothing(&texture([SYNC_PIXEL_SHADING; 2], read, [LAYOUT_GENERIC_READ, SRV], 0)));
    assert!(!texture_orders_nothing(&texture([SYNC_PIXEL_SHADING; 2], read, [LAYOUT_UNDEFINED; 2], 0)));
    assert!(!texture_orders_nothing(&texture([SYNC_PIXEL_SHADING; 2], read, generic, BARRIER_FLAG_DISCARD)));
}

#[test]
fn refining_a_call_leaves_out_only_no_ops_and_exact_repeats() {
    let noop = texture([SYNC_COPY; 2], [ACCESS_COPY_SOURCE; 2], [LAYOUT_COPY_SOURCE; 2], 0);
    let change = texture([SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING], [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE], [LAYOUT_RENDER_TARGET, SRV], 0);
    let mut uav = texture([SYNC_COMPUTE_SHADING; 2], [ACCESS_UNORDERED_ACCESS; 2], [UAV; 2], 0);
    uav.resource = 0x80 as *mut _;
    let noop_global = Global { sync: [SYNC_PIXEL_SHADING; 2], access: [ACCESS_SHADER_RESOURCE; 2] };
    let full = FULL;
    let start = || (vec![noop_global, full], vec![noop, change, uav, uav]);
    // Both off: untouched.
    let (mut g, mut t) = start();
    assert_eq!(refine_call(&mut g, &mut t, false, false), [0, 0]);
    assert_eq!((g.len(), t.len()), (2, 4));
    // Deep: the read-to-read no-ops go.
    let (mut g, mut t) = start();
    assert_eq!(refine_call(&mut g, &mut t, true, false), [2, 0]);
    assert_eq!(g, [full]);
    assert_eq!(t.len(), 3);
    assert!(same_texture_barrier(&t[0], &change));
    // Collapse: the repeated UAV wait goes, the first stays.
    let (mut g, mut t) = start();
    assert_eq!(refine_call(&mut g, &mut t, false, true), [0, 1]);
    assert_eq!(t.len(), 3);
    assert!(same_texture_barrier(&t[2], &uav));
    // A layout change is never a repeat, nor a barrier behind another
    // that changes its texture's layout.
    let mut t = vec![change, change];
    assert!(!repeats_earlier(&t, 1));
    let mut leave = texture([SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE], [UAV, SRV], 0);
    leave.resource = uav.resource;
    t = vec![uav, leave, uav];
    assert!(!repeats_earlier(&t, 2));
    // Another texture's barriers between do not matter.
    assert!(repeats_earlier(&[uav, change, uav], 2));
    let mut other = uav;
    other.sub = MIP1;
    assert!(!repeats_earlier(&[uav, other], 1));
}

#[test]
fn switches_leave_discard_zero_auto_and_twin_read_layouts_exact() {
    // `LARP_DISCARD_ZERO` defaults to `Auto` (pooled textures only)
    // whatever the opt-in barrier switches do.
    assert_eq!(parse_discard_zero_mode(None), DiscardZeroMode::Auto);
    for layout in [1, 5, 6, 7, 9, 11, 19, 21, 22, 25, 27, 28] {
        assert!(twin_read_only_layout(layout), "{layout}");
    }
    for layout in [0, 2, 3, 4, 8, 10, 18, 20, 23, 24, 26, 29, 31, LAYOUT_UNDEFINED, 12, 100] {
        assert!(!twin_read_only_layout(layout), "{layout}");
    }
}
