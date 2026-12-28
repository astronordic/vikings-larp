use super::*;

fn write_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_ne_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_ne_bytes());
}

#[test]
fn classify_driver_seat_separates_aircraft_boats_and_land_vehicles() {
    for air in [1, 5, 6] {
        assert_eq!(classify_driver_seat(Some(air)), Seat::AircraftPilot);
    }
    for boat in [9, 10, 11] {
        assert_eq!(classify_driver_seat(Some(boat)), Seat::BoatDriver);
    }
    for land in [0, 2, 7, 8, 12, 13] {
        assert_eq!(classify_driver_seat(Some(land)), Seat::Driver);
    }
    assert_eq!(classify_driver_seat(None), Seat::Driver);
    assert_eq!(classify_driver_seat(Some(99)), Seat::Driver);
}

#[test]
fn auto_center_mode_delays_for_1_5s_and_cycles() {
    assert!(!should_bypass_auto_center_at(AutoCenterMode::On, 100, 200));
    assert!(should_bypass_auto_center_at(AutoCenterMode::Off, 0, 10_000_000));
    assert!(!should_bypass_auto_center_at(AutoCenterMode::Auto, 0, 500_000));
    assert!(should_bypass_auto_center_at(
        AutoCenterMode::Auto,
        1_000_000,
        2_499_999
    ));
    assert!(!should_bypass_auto_center_at(
        AutoCenterMode::Auto,
        1_000_000,
        2_500_000
    ));
    AUTO_CENTER_MODE.store(AutoCenterMode::On as u8, Ordering::SeqCst);
    assert_eq!(cycle_auto_center(), AutoCenterMode::Auto);
    assert_eq!(cycle_auto_center(), AutoCenterMode::Off);
    assert_eq!(cycle_auto_center(), AutoCenterMode::On);
}

#[test]
fn auto_center_hold_resets_springs_and_preserves_internal_pointers() {
    let mut ac = vec![0u64; 0x40]; // 0x200 bytes, 8-byte aligned
    let mut out_vec = [9.0f32, 9.0, 9.0, 9.0];
    let ac_bytes = unsafe {
        std::slice::from_raw_parts_mut(ac.as_mut_ptr().cast::<u8>(), ac.len() * 8)
    };
    let out_ptr = out_vec.as_mut_ptr() as u64;
    write_u64(ac_bytes, 0xe8, out_ptr);
    // Sentinel pointers in the +0x138..+0x178 range (including +0x150 and +0x158)
    // must remain completely untouched so camFollowAutoCenter::Update never dereferences null.
    let sentinel_150 = 0x0000_0267_3bef_0150u64;
    let sentinel_158 = 0x0000_0267_3bef_0158u64;
    write_u64(ac_bytes, 0x150, sentinel_150);
    write_u64(ac_bytes, 0x158, sentinel_158);
    ac_bytes[0x178..0x17c].copy_from_slice(&42.0f32.to_ne_bytes());
    ac_bytes[0x17c..0x180].copy_from_slice(&7.0f32.to_ne_bytes());

    unsafe { hold_auto_center(ac.as_mut_ptr() as u64, 1.25, -0.35) };

    assert_eq!(out_vec, [1.25, -0.35, 0.0, 0.0]);
    let read_f32 = |off: usize| f32::from_ne_bytes(ac_bytes[off..off + 4].try_into().unwrap());
    let read_u64 = |off: usize| u64::from_ne_bytes(ac_bytes[off..off + 8].try_into().unwrap());
    assert_eq!(read_f32(0xf0), 1.25);
    assert_eq!(read_f32(0xf4), -0.35);
    assert_eq!(read_f32(0x80), 1.25);
    assert_eq!(read_f32(0x9c), -0.35);
    assert_eq!(read_f32(0x178), 0.0);
    assert_eq!(read_f32(0x17c), 7.0, "+0x17c must stay untouched");
    assert_eq!(read_u64(0x150), sentinel_150, "+0x150 internal pointer must stay untouched");
    assert_eq!(read_u64(0x158), sentinel_158, "+0x158 internal pointer must stay untouched");
}

#[test]
fn cinematic_camera_active_matches_dominant_director_pointer() {
    let mut arena = vec![0u8; CAM_GAMEPLAY_DIRECTOR + 16];
    let base = arena.as_ptr() as usize;
    let mut cin_a = vec![0u64; 0x60];
    let mut cin_b = vec![0u64; 0x60];
    let gameplay = vec![0u64; 0x60];
    let other = vec![0u64; 0x60];
    let set_rs = |dir: &mut Vec<u64>, val: u32| {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(dir.as_mut_ptr().cast::<u8>(), dir.len() * 8)
        };
        write_u32(bytes, CAM_DIR_RENDER_STATE_OFF as usize, val);
    };
    set_rs(&mut cin_a, 3);
    set_rs(&mut cin_b, 3);
    let cin_a_ptr = cin_a.as_ptr() as u64;
    let cin_b_ptr = cin_b.as_ptr() as u64;
    let game_ptr = gameplay.as_ptr() as u64;
    let other_ptr = other.as_ptr() as u64;
    unsafe {
        assert!(!cinematic_camera_active_in(base).0);
        write_u64(&mut arena, CAM_GAMEPLAY_DIRECTOR, game_ptr);
        write_u64(&mut arena, CAM_CINEMATIC_DIRECTOR, cin_a_ptr);
        write_u64(&mut arena, CAM_CINEMATIC_ALT_DIRECTOR, cin_b_ptr);
        write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, game_ptr);
        assert!(!cinematic_camera_active_in(base).0);
        write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, cin_a_ptr);
        assert_eq!(cinematic_camera_active_in(base), (true, "cinematic_1470"));
        write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, cin_b_ptr);
        assert_eq!(cinematic_camera_active_in(base), (true, "cinematic_1478"));
        write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, game_ptr);
        set_rs(&mut cin_b, 1);
        assert_eq!(cinematic_camera_active_in(base), (true, "cinematic_1478"));
        set_rs(&mut cin_b, 3);
        write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, other_ptr);
        assert_eq!(cinematic_camera_active_in(base), (true, "non_gameplay"));
    }
}

#[test]
fn wheelchair_tag_matches_engine_bitset_layout_and_bounds() {
    let mut arena = vec![0u8; VEH_COMP_POOLS + 16];
    let base = arena.as_ptr() as usize;
    let stride = 0x10usize;
    let ent_idx = 3usize;
    let slot = 2u16;
    let elem_size = 0x700u64;

    let mut comp_map = vec![0xffffu16; (ent_idx + 1) * stride];
    comp_map[ent_idx * stride + VEH_COMP_TAGS] = slot;

    let mut pool_buf = vec![0u64; ((slot as usize + 1) * elem_size as usize) / 8];
    let mut pools = vec![0u64; stride * 2];
    pools[VEH_COMP_TAGS * 2] = pool_buf.as_ptr() as u64;
    pools[VEH_COMP_TAGS * 2 + 1] = elem_size;

    let mut hashes = vec![0x1111_1111u32; 40];
    hashes[37] = VEH_TAG_WHEELCHAIR; // word 1, bit 5

    let mut table = vec![0u64; 8];
    let table_bytes = unsafe {
        std::slice::from_raw_parts_mut(table.as_mut_ptr().cast::<u8>(), table.len() * 8)
    };
    write_u32(table_bytes, 0x14, hashes.len() as u32);
    write_u64(table_bytes, 0x18, hashes.as_ptr() as u64);

    let mut mgr = vec![0u64; 10];
    let mgr_bytes = unsafe {
        std::slice::from_raw_parts_mut(mgr.as_mut_ptr().cast::<u8>(), mgr.len() * 8)
    };
    write_u64(mgr_bytes, 0x10, table.as_ptr() as u64);
    write_u32(mgr_bytes, 0x3c, 64);

    write_u32(&mut arena, VEH_COMP_STRIDE, stride as u32);
    write_u64(&mut arena, VEH_COMP_MAP, comp_map.as_ptr() as u64);
    write_u64(&mut arena, VEH_COMP_POOLS, pools.as_ptr() as u64);
    write_u64(&mut arena, VEH_TAG_MGR, mgr.as_ptr() as u64);

    let veh_handle = 0x0004_0000u32 | ent_idx as u32;
    let ped_handle = 0x0006_0000u32 | ent_idx as u32;
    let comp_off = (slot as usize) * (elem_size as usize);
    let word_off = comp_off + VEH_TAGS_BITSET_OFF as usize + (37 >> 5) * 4;

    unsafe {
        // Bit clear -> not a wheelchair.
        assert!(!veh_has_tag(base, veh_handle, VEH_TAG_WHEELCHAIR));
        assert!(!veh_has_tag(base, ped_handle, VEH_TAG_WHEELCHAIR));

        // Set bit 37 (word 1, bit 5) -> detected as wheelchair.
        let pool_bytes = std::slice::from_raw_parts_mut(
            pool_buf.as_mut_ptr().cast::<u8>(),
            pool_buf.len() * 8,
        );
        write_u32(pool_bytes, word_off, 1u32 << (37 & 31));
        assert!(veh_has_tag(base, veh_handle, VEH_TAG_WHEELCHAIR));

        // Bit index past manager limit -> rejected.
        write_u32(mgr_bytes, 0x3c, 37);
        assert!(!veh_has_tag(base, veh_handle, VEH_TAG_WHEELCHAIR));
        write_u32(mgr_bytes, 0x3c, 64);
        assert!(veh_has_tag(base, veh_handle, VEH_TAG_WHEELCHAIR));

        // Bitset word past component elem_size -> safely rejected without OOB read.
        pools[VEH_COMP_TAGS * 2 + 1] = VEH_TAGS_BITSET_OFF + 4;
        assert!(!veh_has_tag(base, veh_handle, VEH_TAG_WHEELCHAIR));
    }
}
