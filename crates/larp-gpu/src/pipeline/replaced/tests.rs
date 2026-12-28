use super::*;

#[test]
fn audited_fingerprints_have_exactly_one_store_kind() {
    for (list, expected, count) in [
        (VERIFIED_BUFFERS, Stores::Buffer, 14),
        (VERIFIED_IMAGES, Stores::Image, 26),
        (VERIFIED_BOTH, Stores::Mixed, 2),
    ] {
        assert_eq!(list.len(), count);
        assert!(list.windows(2).all(|w| w[0] < w[1]));
        for hash in list {
            assert_eq!(classify_hash(hash), Some(expected));
        }
    }
    assert_eq!(classify_hash(&"0".repeat(64)), None);
    assert_eq!(classify(b"short container"), None);
}

/// A PSV0 resource record: type, space, bounds and (version 2) kind.
fn record(ty: u32, space: u32, first: u32, last: u32, kind: Option<u32>) -> Vec<u8> {
    let mut r: Vec<u8> = [ty, space, first, last].iter().flat_map(|w| w.to_le_bytes()).collect();
    if let Some(kind) = kind {
        r.extend(kind.to_le_bytes());
        r.extend(0u32.to_le_bytes());
    }
    r
}

fn psv(records: &[Vec<u8>]) -> Vec<u8> {
    const INFO: u32 = 24;
    let mut p = INFO.to_le_bytes().to_vec();
    p.extend(std::iter::repeat_n(0u8, INFO as usize));
    p.extend((records.len() as u32).to_le_bytes());
    if let Some(first) = records.first() {
        p.extend((first.len() as u32).to_le_bytes());
        for r in records {
            p.extend(r);
        }
    }
    p
}

/// A DXIL part of shader model `major.minor` (not a module the store
/// scan reads: what it cannot read it bounds as `Mixed`).
fn dxil(major: u32, minor: u32) -> Vec<u8> {
    let mut d = ((5 << 16) | (major << 4) | minor).to_le_bytes().to_vec();
    d.extend([0u8; 28]);
    d
}

fn container(parts: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
    let header = 0x20 + 4 * parts.len();
    let mut offsets = Vec::new();
    let mut body = Vec::new();
    for (fourcc, data) in parts {
        offsets.push((header + body.len()) as u32);
        body.extend(fourcc);
        body.extend((data.len() as u32).to_le_bytes());
        body.extend(data);
    }
    let total = header + body.len();
    let mut c = b"DXBC".to_vec();
    c.extend([0u8; 16]);
    c.extend(1u16.to_le_bytes());
    c.extend(0u16.to_le_bytes());
    c.extend((total as u32).to_le_bytes());
    c.extend((parts.len() as u32).to_le_bytes());
    for o in offsets {
        c.extend(o.to_le_bytes());
    }
    c.extend(body);
    c
}

fn shader(model: (u32, u32), sfi0: Option<u64>, records: &[Vec<u8>]) -> Vec<u8> {
    let mut parts = vec![(*b"DXIL", dxil(model.0, model.1)), (*b"PSV0", psv(records))];
    if let Some(flags) = sfi0 {
        parts.push((*b"SFI0", flags.to_le_bytes().to_vec()));
    }
    container(&parts)
}

#[test]
fn replacements_outside_the_audit_are_bounded_by_their_declared_uavs() {
    let srv = record(3, 0, 0, 3, Some(2));
    let rw_structured = record(8, 0, 0, 0, Some(12));
    let rw_typed_buffer = record(UAV_TYPED, 0, 1, 1, Some(KIND_TYPED_BUFFER));
    let rw_texture = record(UAV_TYPED, 0, 2, 2, Some(2));
    let rw_feedback = record(UAV_TYPED, 0, 3, 3, Some(17));
    // Reads only: nothing is stored.
    assert_eq!(classify_replacement(&shader((6, 0), None, std::slice::from_ref(&srv))), Stores::ReadOnly);
    assert_eq!(classify_replacement(&shader((6, 0), None, &[])), Stores::ReadOnly);
    // Buffers only, however typed.
    assert_eq!(
        classify_replacement(&shader((6, 5), None, &[srv.clone(), rw_structured.clone(), rw_typed_buffer.clone()])),
        Stores::Buffer
    );
    // A texture UAV of any dimension, sampler feedback among them.
    assert_eq!(classify_replacement(&shader((6, 0), None, std::slice::from_ref(&rw_texture))), Stores::Image);
    assert_eq!(classify_replacement(&shader((6, 0), None, std::slice::from_ref(&rw_feedback))), Stores::Image);
    assert_eq!(classify_replacement(&shader((6, 0), None, &[rw_structured.clone(), rw_texture.clone()])), Stores::Mixed);
}

#[test]
fn declared_uavs_never_bound_what_they_cannot_see() {
    let rw_structured = record(8, 0, 0, 0, Some(12));
    // A typed UAV of PSV0's first version has no dimension: both kinds.
    assert_eq!(classify_replacement(&shader((6, 0), None, &[record(UAV_TYPED, 0, 0, 0, None)])), Stores::Mixed);
    // Shader model 6.6 may index the heap: without SFI0, or with the
    // flag, nothing is bounded.
    assert_eq!(classify_replacement(&shader((6, 6), None, std::slice::from_ref(&rw_structured))), Stores::Mixed);
    assert_eq!(
        classify_replacement(&shader((6, 7), Some(RESOURCE_HEAP_INDEXING), std::slice::from_ref(&rw_structured))),
        Stores::Mixed
    );
    assert_eq!(classify_replacement(&shader((6, 6), Some(0), std::slice::from_ref(&rw_structured))), Stores::Buffer);
    // Title memory bound by address counts as a buffer store.
    let memory = u32::from(larp_shader::emit::SLOT_MEMORY);
    let by_address = record(4, larp_shader::emit::ROOT_CBV_SPACE, memory, memory, Some(11));
    assert_eq!(classify_replacement(&shader((6, 0), None, &[by_address])), Stores::Buffer);
    // Malformed records and containers give no bound.
    assert_eq!(classify_replacement(&shader((6, 0), None, &[record(42, 0, 0, 0, Some(2))])), Stores::Mixed);
    assert_eq!(classify_replacement(&shader((6, 0), None, &[record(8, 0, 4, 1, Some(12))])), Stores::Mixed);
    assert_eq!(classify_replacement(b"not a container"), Stores::Mixed);
    assert_eq!(classify_replacement(&container(&[(*b"DXIL", dxil(6, 0))])), Stores::Mixed);
}

#[test]
fn provenance_flags_map_to_kinds_and_unknown_is_mixed() {
    type P = StoreProvenance;
    let with = |flags: u16| P { store_flags: flags, accesses_resources: true, written_table_uavs: Vec::new() };
    assert_eq!(Stores::of_provenance(&P::no_stores()), Stores::ReadOnly);
    assert_eq!(Stores::of_provenance(&P::unknown()), Stores::Mixed);
    assert_eq!(Stores::of_provenance(&with(P::STORES_ROOT_UAV)), Stores::Buffer);
    assert_eq!(Stores::of_provenance(&with(P::STORES_FIXED_TABLE_BUF | P::HAS_ATOMICS)), Stores::Buffer);
    assert_eq!(Stores::of_provenance(&with(P::STORES_FAULT_RING)), Stores::Buffer);
    assert_eq!(Stores::of_provenance(&with(P::STORES_DYNAMIC_HEAP_IMG)), Stores::Image);
    assert_eq!(Stores::of_provenance(&with(P::STORES_FIXED_TABLE_BUF | P::STORES_FIXED_TABLE_IMG)), Stores::Mixed);
    // An atomic of no named kind, or a flag not known here: anything.
    assert_eq!(Stores::of_provenance(&with(P::HAS_ATOMICS)), Stores::Mixed);
    assert_eq!(Stores::of_provenance(&with(1 << 12)), Stores::Mixed);
}

#[test]
fn kinds_meet_conservatively() {
    use Stores::*;
    let all = [ReadOnly, Buffer, Image, Mixed];
    for a in all {
        assert_eq!(a.within(Mixed), a);
        assert_eq!(a.within(ReadOnly), ReadOnly);
        for b in all {
            let met = a.within(b);
            assert!(met.writes_buffers() <= a.writes_buffers() && met.writes_images() <= b.writes_images());
        }
    }
    assert!(!Buffer.writes_images() && Image.writes_images() && ReadOnly.is_read_only());
}
