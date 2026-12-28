use super::*;

fn empty_groups(count: usize) -> Vec<u8> {
    let mut buf = vec![0u8; count * GROUP];
    for g in 0..count {
        buf[g * GROUP..g * GROUP + 16].fill(0x80);
    }
    buf
}

fn write_slot(buf: &mut [u8], group: usize, slot: usize, ctrl: u8, key: u32) {
    let at = group * GROUP;
    buf[at + slot] = ctrl;
    buf[at + 0x10 + 8 * slot..at + 0x14 + 8 * slot].copy_from_slice(&key.to_le_bytes());
}

#[test]
fn mode_defaults_on_and_honors_opt_out_and_report() {
    assert_eq!(parse_mode(None), Some(ACT));
    assert_eq!(parse_mode(Some("")), Some(ACT));
    assert_eq!(parse_mode(Some(" 1 ")), Some(ACT));
    assert_eq!(parse_mode(Some("on")), Some(ACT));
    assert_eq!(parse_mode(Some("true")), Some(ACT));
    assert_eq!(parse_mode(Some("0")), Some(OFF));
    assert_eq!(parse_mode(Some("off")), Some(OFF));
    assert_eq!(parse_mode(Some("false")), Some(OFF));
    assert_eq!(parse_mode(Some("report")), Some(REPORT));
    assert_eq!(parse_mode(Some("bogus")), None);
}

#[test]
fn held_in_map_terminates_on_full_table_without_empty_bytes() {
    let count = 4usize;
    let mut buf = vec![0u8; count * GROUP];
    // Fill every single control byte with non-empty, non-matching tags (no 0x80 anywhere).
    let missing_key = 0x1234_5678u32;
    let missing_tag = (hash(missing_key) & 0x7F) as u8;
    let colliding_tag = missing_tag;
    let decoy_key = 0x00AA_BBCCu32;
    for g in 0..count {
        for s in 0..16 {
            write_slot(&mut buf, g, s, colliding_tag, decoy_key);
        }
    }
    // SAFETY: `buf` holds `count * GROUP` bytes and `count` is a power of two.
    assert_eq!(unsafe { held_in_map(count as u32, buf.as_ptr() as usize, missing_key) }, Some(false));

    // Place the real key in the wrapped predecessor group at slot 15.
    let home = (hash(missing_key) >> 7) as usize & (count - 1);
    let wrapped = (home + count - 1) & (count - 1);
    write_slot(&mut buf, wrapped, 15, missing_tag, missing_key);
    assert_eq!(unsafe { held_in_map(count as u32, buf.as_ptr() as usize, missing_key) }, Some(true));
}

#[test]
fn held_in_map_scans_past_empty_slots_and_checks_key_after_tag_match() {
    let count = 4usize;
    let mut buf = empty_groups(count);
    let key = 0x0402_0015u32;
    let h = hash(key);
    let tag = (h & 0x7F) as u8;
    let home = (h >> 7) as usize & (count - 1);
    let next = (home + 1) & (count - 1);

    // Put a tag-colliding wrong key in the home group while leaving empty 0x80 bytes.
    write_slot(&mut buf, home, 3, tag, key ^ 1);
    assert_eq!(unsafe { held_in_map(count as u32, buf.as_ptr() as usize, key) }, Some(false));

    // Put the real key in the next group past the home group's 0x80 bytes.
    write_slot(&mut buf, next, 11, tag, key);
    assert_eq!(unsafe { held_in_map(count as u32, buf.as_ptr() as usize, key) }, Some(true));
}

#[test]
fn held_in_map_rejects_invalid_headers() {
    let buf = empty_groups(4);
    let ptr = buf.as_ptr() as usize;
    assert_eq!(unsafe { held_in_map(0, ptr, 1) }, None);
    assert_eq!(unsafe { held_in_map(3, ptr, 1) }, None);
    assert_eq!(unsafe { held_in_map(MAP_MOST << 1, ptr, 1) }, None);
    assert_eq!(unsafe { held_in_map(4, 0, 1) }, None);
    assert_eq!(unsafe { same_slot_gen_in_map(0, ptr, 1) }, None);
    assert_eq!(unsafe { same_slot_gen_in_map(3, ptr, 1) }, None);
    assert_eq!(unsafe { same_slot_gen_in_map(4, 0, 1) }, None);
}

#[test]
fn same_slot_gen_finds_reused_slot_and_ignores_empty_bytes() {
    let count = 2usize;
    let mut buf = empty_groups(count);
    let pool_and_index = 0x0012_3456u32;
    let key_gen5 = pool_and_index | (5 << 22);
    let key_gen9 = pool_and_index | (9 << 22);

    // Empty slot (0x80) holding the same bytes must be ignored.
    write_slot(&mut buf, 0, 2, 0x80, key_gen9);
    assert_eq!(unsafe { same_slot_gen_in_map(count as u32, buf.as_ptr() as usize, key_gen5) }, None);

    // Live slot (high bit 0) with a different generation is reported.
    write_slot(&mut buf, 1, 7, 0x3A, key_gen9);
    assert_eq!(unsafe { same_slot_gen_in_map(count as u32, buf.as_ptr() as usize, key_gen5) }, Some(9));
    // Exact same key is not reported as a generation mismatch.
    assert_eq!(unsafe { same_slot_gen_in_map(count as u32, buf.as_ptr() as usize, key_gen9) }, None);
}

#[test]
fn key_of_from_pool_table_packs_bits_and_guards_nulls() {
    assert_eq!(unsafe { key_of_from_pool_table(0, 0) }, Some((NO_OBJECT, 0, 0, 0)));

    let mut object = vec![0u8; 0x40];
    let pool_idx = 5u8;
    object[POOL_AT] = pool_idx;
    let base_addr = 0x1_0000usize;
    let stride = 0x80u32;
    let index = 12u32;
    let obj_addr = object.as_ptr() as usize;
    // Build a synthetic descriptor covering index 12 relative to `obj_addr`.
    let first = obj_addr.wrapping_sub((index as usize) * (stride as usize));
    let mut generations = vec![0u32; (index as usize) + 1];
    let generation = 0x1ABu32;
    generations[index as usize] = generation << 17;

    let mut desc = [0u8; 0x30];
    desc[0..8].copy_from_slice(&first.to_le_bytes());
    desc[STRIDE_AT..STRIDE_AT + 4].copy_from_slice(&stride.to_le_bytes());
    desc[GENERATIONS_AT..GENERATIONS_AT + 8].copy_from_slice(&(generations.as_ptr() as usize).to_le_bytes());

    let mut pools = [0usize; 8];
    pools[pool_idx as usize] = desc.as_ptr() as usize;
    let expected_key = index | (u32::from(pool_idx) << 17) | (generation << 22);
    assert_eq!(
        unsafe { key_of_from_pool_table(pools.as_ptr() as usize, obj_addr) },
        Some((expected_key, pool_idx, index, generation << 17))
    );

    // Zero stride or null descriptor returns None instead of faulting.
    desc[STRIDE_AT..STRIDE_AT + 4].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(unsafe { key_of_from_pool_table(pools.as_ptr() as usize, obj_addr) }, None);
    desc[0..8].copy_from_slice(&base_addr.to_le_bytes());
    pools[pool_idx as usize] = 0;
    assert_eq!(unsafe { key_of_from_pool_table(pools.as_ptr() as usize, obj_addr) }, None);
}

#[test]
fn install_with_unknown_hash_never_touches_image() {
    let before = MODE.load(Ordering::Relaxed);
    // Base `1` would fault on any read.
    unsafe { install("0000", 1) };
    assert_eq!(MODE.load(Ordering::Relaxed), before);
}
