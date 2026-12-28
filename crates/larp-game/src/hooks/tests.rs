use super::*;

#[test]
fn the_instance_lists_end_pointer_follows_its_last_entry() {
    let l = hooks(crate::KNOWN_BUILDS[0].blake3).unwrap().instance_list.unwrap();
    assert_eq!(l.first + 47_500 * l.entry, l.end_at);
    // The batch records end at their count: 16 bytes each from +0x93F6820.
    assert_eq!(0x93F_6820 + l.batches * 16, l.batches_at);
    assert!(l.one.entry.len() >= 5 && l.many.entry.len() >= 5);
}

#[test]
fn photo_layout_sites_call_the_same_retail_initializer() {
    let copy = retail().copy_back.unwrap();
    assert_eq!(copy.calls.linear_layout_init, 0x1F7_A220);
    assert_eq!(copy.linear_layout_inits.map(|s| s.rva), [0x249_ABBA, 0x249_C28C, 0x249_C75B]);
    for site in copy.linear_layout_inits {
        assert_eq!(site.bytes[0], 0xE8);
        let delta = i32::from_le_bytes(site.bytes[1..].try_into().unwrap());
        assert_eq!((site.rva + 5).checked_add_signed(delta as isize), Some(copy.calls.linear_layout_init));
    }
    assert_eq!(copy.query_read.rva, 0x149_1356);
    assert!(hooks(&retail().blake3[..63]).and_then(|h| h.copy_back).is_none());
}

#[test]
fn weather_hook_table_is_consistent() {
    let w = hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
        .and_then(|h| h.weather)
        .expect("the build's weather entry");

    let p = w.overtime_persist_patch;
    assert_eq!(p.old, &[0x41, 0xB0, 0x01]);
    assert_eq!(p.new, &[0x41, 0x88, 0xD8]);
    assert_eq!(p.old.len(), p.new.len());
    assert_eq!(p.old[0], p.new[0]);
    assert!(p.rva != 0);

    let disp = i32::from_le_bytes(w.clear_weather_persist.entry[2..6].try_into().unwrap()) as isize;
    let target = (w.clear_weather_persist.rva + 6).wrapping_add_signed(disp);
    assert_eq!(target, w.globals.force_type_idx);

    let disp = i32::from_le_bytes(w.get_prev_day_pattern.entry[5..9].try_into().unwrap()) as isize;
    let target = (w.get_prev_day_pattern.rva + 9).wrapping_add_signed(disp);
    assert_eq!(target, w.globals.weather_sets_ptr);

    let sites = [
        ("clear_weather_persist", w.clear_weather_persist),
        ("reset_weather_overrides", w.reset_weather_overrides),
        ("find_weather_in_season", w.find_weather_in_season),
        ("handoff_to_dynamic", w.handoff_to_dynamic),
        ("eval_offset_hours", w.eval_offset_hours),
        ("get_prev_day_pattern", w.get_prev_day_pattern),
        ("update_dynamic", w.update_dynamic),
        ("update_overtime", w.update_overtime),
        ("weather_clock_save", w.weather_clock_save),
        ("weather_clock_load", w.weather_clock_load),
    ];
    let mut rvas = vec![p.rva];
    for (name, f) in sites {
        assert!(!f.entry.is_empty(), "{name}: no entry pattern");
        assert!(f.rva != 0, "{name}: no offset");
        for &off in f.rip_relative {
            assert!(off + 4 <= f.entry.len(), "{name}: RIP-relative read at {off} past entry");
        }
        rvas.push(f.rva);
    }
    let named = rvas.len();
    rvas.sort_unstable();
    rvas.dedup();
    assert_eq!(rvas.len(), named, "two hook sites share one offset");
    assert_eq!(named, 11, "the table names eleven sites");
}

/// The weather engine has its own mutex, distinct from the script mutex;
/// the season sync must hold the engine's while it mutates its globals.
#[test]
fn weather_mutex_is_distinct_from_script_mutex() {
    let w = hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
        .and_then(|h| h.weather)
        .expect("the build's weather entry");
    assert_eq!(w.globals.script_mutex, 0xAAD_44E0);
    assert_eq!(w.globals.weather_mutex, 0xAB4_5E60);
}

/// Each aim vignette guard ends in the short `jne` that becomes a `jmp`.
#[test]
fn the_aim_vignette_guards_end_in_a_short_jne() {
    let p = hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
        .and_then(|h| h.aim_vignette)
        .expect("the build's entry");
    assert_eq!(p.jumps(), [0x49_6ab6, 0x49_6b51]);
    for ((rva, bytes), jump) in p.guards.into_iter().zip(p.jumps()) {
        assert_eq!(bytes[bytes.len() - 2], 0x75, "a jne rel8");
        assert!(bytes[bytes.len() - 1] < 0x80, "a jump forward, over the block");
        assert_eq!(rva + bytes.len() - 2, jump);
    }
}

/// The turn limit is one `ja rel32` made nops of the same length: the way
/// of a slow turn, with nothing else in the function moved.
#[test]
fn the_turn_limit_is_a_ja_made_nops_of_its_length() {
    for h in HOOKS {
        let Some(l) = h.turn_limit else { continue };
        assert_eq!(l.old.len(), l.new.len());
        assert_eq!(l.old[..2], [0x0F, 0x87], "a ja rel32");
        assert!(l.new.iter().all(|&b| b == 0x90));
    }
    let l = hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
        .and_then(|h| h.turn_limit)
        .expect("1.0.2.1 turn_limit entry");
    assert_eq!(l.rva, 0x87_52D4);
    assert_eq!(l.old, [0x0F, 0x87, 0x26, 0x03, 0x00, 0x00]);
}

#[test]
fn the_audio_mix_unlock_is_a_je_to_the_unlocking_exit() {
    let p = retail().audio_mix_unlock.expect("1.0.2.1 audio_mix_unlock entry");
    assert_eq!(p.rva, 0x526_7747);
    let target = |bytes: &[u8]| {
        assert_eq!(bytes.len(), 6);
        assert_eq!(bytes[..2], [0x0F, 0x84], "je rel32");
        let disp = i32::from_le_bytes(bytes[2..].try_into().unwrap());
        (p.rva + 6).wrapping_add_signed(disp as isize)
    };
    assert_eq!(target(p.old), 0x526_7CFB);
    assert_eq!(target(p.new), 0x526_7C7F);
    assert!(hooks(&"0".repeat(64)).and_then(|h| h.audio_mix_unlock).is_none());
}

fn retail() -> &'static Hooks {
    hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93").unwrap()
}

#[test]
fn range_allocator_rejects_indices_from_the_lower_head_through_ffff() {
    let r = retail().range_allocator.unwrap();
    let p = r.is_free_node_head;
    assert_eq!(p.rva + 7, 0xAD_52E2);
    assert_eq!(p.old[..3], [0x66, 0x39, 0x0D], "cmp word [rip+disp32], cx");
    let disp = i32::from_le_bytes(p.old[3..7].try_into().unwrap()) as isize;
    assert_eq!((p.rva + 7).wrapping_add_signed(disp), r.head_a);
    assert_eq!(p.new[..7], p.old[..7]);
    assert_eq!(p.old[7..], [0x74, 0x0A], "je short");
    assert_eq!(p.new[7..], [0x76, 0x0A], "jbe short to the same rejection path");
}

#[test]
fn range_allocator_uses_the_slot_entry_and_its_own_recursive_lock() {
    let r = retail().range_allocator.unwrap();
    let f = r.slot_ensure;
    assert_eq!(f.rva, 0xBC_0380);
    assert_eq!(
        f.entry,
        [0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x41, 0x8B, 0x68, 0x04, 0x4C, 0x89, 0xC7]
    );
    assert!(f.rip_relative.is_empty());
    let pager = retail().stream_pager.unwrap();
    assert_eq!(r.lock_object, 0x76B_8E70);
    assert_ne!(r.lock_object, pager.lock);
    assert_eq!((r.lock.rva, r.unlock.rva), (pager.lock_fn, pager.unlock_fn));
}

#[test]
fn range_allocator_globals_match_the_retail_initializer() {
    let r = retail().range_allocator.unwrap();
    assert_eq!(r.capacity, 0x908_F01C);
    assert_eq!(r.watermark, r.capacity + 0x12);
    assert_eq!(r.head_a, r.capacity + 0x14);
    assert_eq!(r.head_b, r.capacity + 0x16);
}

#[test]
fn spin_fix_sites_match_larp_more_better_v063() {
    let s = retail().spin_fixes.expect("1.0.2.1 spin_fixes entry");
    assert_eq!(s.critical_lock.rva, 0x4B40);
    assert_eq!(s.mpmc_pop.rva, 0x4D9_DA60);
    assert_eq!(s.frameheap_alloc.rva, 0x3_1E30);
    assert_eq!((s.critical_slow_wait, s.get_current_tid, s.tls_tid_at), (0xA7_C330, 0x10D_65A0, 0x1454));
    assert_eq!(
        [s.frameheap_align_table, s.frameheap_bias, s.frameheap_base, s.frameheap_buffers, s.frameheap_state],
        [0x620_85C0, 0x77A_E2A0, 0x77A_E310, 0x77A_E1D0, 0x77A_E340]
    );
    assert_eq!(s.frameheap_buffer_stride, 0x18);
    for (name, f) in [("critical_lock", s.critical_lock), ("mpmc_pop", s.mpmc_pop), ("frameheap_alloc", s.frameheap_alloc)] {
        // `larp_loader::replace` / `detour` take 5..=19 whole bytes.
        assert!((5..=19).contains(&f.entry.len()), "{name}: {} bytes", f.entry.len());
        assert!(f.rip_relative.is_empty(), "{name}: no RIP-relative operand is copied");
    }
    // The lock's first six bytes are the ones every other caller of it
    // checks (range allocator, native actions): the spin fix must go in
    // after them.
    let r = retail().range_allocator.unwrap();
    assert_eq!(r.lock.rva, s.critical_lock.rva);
    assert_eq!(s.critical_lock.entry[..r.lock.entry.len()], *r.lock.entry);
    // `mov eax, [rcx+4]` reads the dequeue cursor the replacement CASes.
    assert_eq!(s.mpmc_pop.entry[..3], [0x8B, 0x41, 0x04]);
    // Prologue ends `sub rsp, imm8` on both pushes-only functions.
    assert_eq!(s.critical_lock.entry[s.critical_lock.entry.len() - 4..], [0x48, 0x83, 0xEC, 0x28]);
    assert_eq!(s.frameheap_alloc.entry[s.frameheap_alloc.entry.len() - 4..], [0x48, 0x83, 0xEC, 0x38]);
    assert!(hooks(&"0".repeat(64)).and_then(|h| h.spin_fixes).is_none());
}

#[test]
fn alias_target_loop_sites_fit_together() {
    let c = retail().capacities.unwrap();
    let (numbers, call, again) = (c.alias_map_numbers, c.alias_map_call, c.alias_map_again);
    assert_eq!(numbers.old.len(), numbers.new.len());
    assert_eq!(again.old.len(), again.new.len());
    // The call names the function for one page.
    let to = i32::from_le_bytes(call.bytes[1..].try_into().unwrap()) as isize;
    assert_eq!((call.rva + 5).wrapping_add_signed(to), c.alias_map_page);
    // The jump back goes to the loads: the loop is all between them.
    let back = again.old[4] as i8 as isize;
    assert_eq!((again.rva + 5).wrapping_add_signed(back), numbers.rva);
    // The table's address is loaded again behind the call, by an
    // instruction that moves with the table: apart from all three.
    assert_eq!(c.alias_page_table_uses[1].0, call.rva + 5);
    assert!(numbers.rva + numbers.old.len() <= call.rva && call.rva + 5 + 7 <= again.rva);
}

#[test]
fn mip_job_alloc_is_its_own_site_with_a_plain_prologue() {
    let p = retail().stream_pager.unwrap();
    let f = p.mip_job_alloc;
    assert_eq!(f.rva, 0x20C_F700);
    assert_eq!(f.entry, [0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCF]);
    assert!(f.rip_relative.is_empty());
    for other in [p.init, p.alloc_map, p.free_map, p.span_encode, p.readback_dest] {
        assert_ne!(other.rva, f.rva);
    }
}
