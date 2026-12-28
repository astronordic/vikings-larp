use super::*;

fn smt_core(lp0: u8, lp1: u8, eff: u8, l3_domain: u8, l3_size: u64) -> PhysicalCore {
    PhysicalCore {
        efficiency_class: eff,
        l3_domain,
        l3_size,
        lps: vec![lp0, lp1],
    }
}

fn single_core(lp: u8, eff: u8, l3_domain: u8, l3_size: u64) -> PhysicalCore {
    PhysicalCore {
        efficiency_class: eff,
        l3_domain,
        l3_size,
        lps: vec![lp],
    }
}

#[test]
fn env_parsing_handles_all_modes_and_defaults_to_hybrid_auto() {
    assert_eq!(
        parse_smt_policy_mode(None),
        (SmtPolicyMode::HybridAuto, false)
    );
    for v in ["auto", "hybrid", "hybrid-auto", "HYBRID_AUTO"] {
        assert_eq!(
            parse_smt_policy_mode(Some(v)),
            (SmtPolicyMode::HybridAuto, false),
            "value={v:?}"
        );
    }
    for v in ["", "0", "off", "OFF", "false", "no", " 0 "] {
        assert_eq!(
            parse_smt_policy_mode(Some(v)),
            (SmtPolicyMode::Off, false),
            "value={v:?}"
        );
    }
    for v in ["prio", "PRIO", "priority", " prio "] {
        assert_eq!(
            parse_smt_policy_mode(Some(v)),
            (SmtPolicyMode::Prio, false),
            "value={v:?}"
        );
    }
    for v in ["1", "on", "ON", "true", "yes", "full", " 1 "] {
        assert_eq!(
            parse_smt_policy_mode(Some(v)),
            (SmtPolicyMode::Full, false),
            "value={v:?}"
        );
    }
    for v in ["2", "bogus", "affinity"] {
        assert_eq!(
            parse_smt_policy_mode(Some(v)),
            (SmtPolicyMode::Off, true),
            "value={v:?}"
        );
    }
}

#[test]
fn topology_8c16t_zen5_9850x3d() {
    let cores: Vec<PhysicalCore> = (0..8u8)
        .map(|c| smt_core(c * 2, c * 2 + 1, 0, 0, 96 * 1024 * 1024))
        .collect();
    let plan = SmtPlan::from_cores(&cores, 0xFFFF).expect("8C/16T must produce a plan");
    assert_eq!(plan.kind, SmtTopologyKind::SingleCcdSmt);
    assert_eq!(plan.physical_cores, 8);
    assert_eq!(plan.logical_processors, 16);
    assert_eq!(plan.critical_tick_lps, vec![0, 4, 8]);
    assert_eq!(plan.critical_render_lps, vec![2, 6, 10]);
    assert_eq!(plan.background_lps, vec![13, 15]);
    for &lp in &plan.background_lps {
        assert!(
            lp >= 4,
            "background LP {lp} must not collide with cores 0 or 1"
        );
        assert_eq!(lp % 2, 1, "background LP {lp} should be an SMT sibling");
    }
}

#[test]
fn canonical_partition_ignores_startup_parking_and_respects_existing_cpuset_restriction() {
    // Dual-CCD 16C/32T X3D where CCD1 (LPs 16..31) is parked at startup.
    // Canonical plan built from full process_mask (0xFFFF_FFFF) MUST still be MultiCcd!
    let mut cores = Vec::new();
    for c in 0..8u8 {
        cores.push(smt_core(c * 2, c * 2 + 1, 0, 0, 96 * 1024 * 1024));
    }
    for c in 8..16u8 {
        cores.push(smt_core(c * 2, c * 2 + 1, 0, 1, 32 * 1024 * 1024));
    }
    let canon = SmtPlan::from_cores(&cores, 0xFFFF_FFFF).expect("dual-CCD canonical plan");
    assert_eq!(canon.kind, SmtTopologyKind::MultiCcd);
    assert_eq!(canon.background_lps, (16..32u8).collect::<Vec<_>>());

    // While CCD1 is parked (live eligible = 0x0000_FFFF), BG tier is temporarily ineligible
    // instead of misclassifying BG onto CCD0; once CCD1 unparks (0xFFFF_FFFF), BG uses CCD1!
    assert!(
        filter_lps_for_live_eligibility(&canon, ThreadRole::Background, 0x0000_FFFF).is_empty()
    );
    assert_eq!(
        filter_lps_for_live_eligibility(&canon, ThreadRole::Background, 0xFFFF_FFFF),
        (16..32u8).collect::<Vec<_>>()
    );

    // An existing process-default selection excludes LP 0 but allows the remaining TICK CPUs.
    let existing_mask = 0xFFF0;
    assert_eq!(
        filter_lps_for_live_eligibility(&canon, ThreadRole::CriticalTick, existing_mask),
        vec![4, 8, 12],
    );
}

#[test]
fn topology_6c12t_single_ccd() {
    let cores: Vec<PhysicalCore> = (0..6u8)
        .map(|c| smt_core(c * 2, c * 2 + 1, 0, 0, 32 * 1024 * 1024))
        .collect();
    let plan = SmtPlan::from_cores(&cores, 0x0FFF).expect("6C/12T must produce a plan");
    assert_eq!(plan.kind, SmtTopologyKind::SingleCcdSmt);
    assert_eq!(plan.critical_tick_lps, vec![0, 4]);
    assert_eq!(plan.critical_render_lps, vec![2, 6]);
    assert_eq!(plan.background_lps, vec![9, 11]);
}

#[test]
fn topology_16c32t_and_12c24t_dual_ccd_ryzen() {
    let mut sym = Vec::new();
    for c in 0..8u8 {
        sym.push(smt_core(c * 2, c * 2 + 1, 0, 0, 32 * 1024 * 1024));
    }
    for c in 8..16u8 {
        sym.push(smt_core(c * 2, c * 2 + 1, 0, 1, 32 * 1024 * 1024));
    }
    let plan = SmtPlan::from_cores(&sym, 0xFFFF_FFFF).expect("16C/32T dual-CCD");
    assert_eq!(plan.kind, SmtTopologyKind::MultiCcd);
    assert_eq!(plan.critical_tick_lps, vec![0, 4, 8, 12]);
    assert_eq!(plan.critical_render_lps, vec![2, 6, 10, 14]);
    assert_eq!(plan.background_lps, (16..32u8).collect::<Vec<_>>());

    let mut vcache_ccd1 = Vec::new();
    for c in 0..8u8 {
        vcache_ccd1.push(smt_core(c * 2, c * 2 + 1, 0, 0, 32 * 1024 * 1024));
    }
    for c in 8..16u8 {
        vcache_ccd1.push(smt_core(c * 2, c * 2 + 1, 0, 1, 96 * 1024 * 1024));
    }
    let plan_x3d = SmtPlan::from_cores(&vcache_ccd1, 0xFFFF_FFFF).expect("X3D dual-CCD");
    assert_eq!(plan_x3d.critical_tick_lps, vec![16, 20, 24, 28]);
    assert_eq!(plan_x3d.critical_render_lps, vec![18, 22, 26, 30]);
    assert_eq!(plan_x3d.background_lps, (0..16u8).collect::<Vec<_>>());

    let mut c12 = Vec::new();
    for c in 0..6u8 {
        c12.push(smt_core(c * 2, c * 2 + 1, 0, 0, 96 * 1024 * 1024));
    }
    for c in 6..12u8 {
        c12.push(smt_core(c * 2, c * 2 + 1, 0, 1, 32 * 1024 * 1024));
    }
    let restricted = SmtPlan::from_cores(&c12, 0x00FF_F003).expect("CCD1 eligible");
    assert_eq!(restricted.critical_tick_lps, vec![12, 16, 20]);
    assert_eq!(restricted.critical_render_lps, vec![14, 18, 22]);
    assert_eq!(restricted.background_lps, vec![0, 1]);
    assert_eq!(SmtPlan::from_cores(&c12, 0x0003_F03F), None);
}

#[test]
fn topology_intel_hybrid_p_and_e_with_and_without_ht_and_domain_split_guard() {
    let mut raptor = Vec::new();
    for c in 0..8u8 {
        raptor.push(smt_core(c * 2, c * 2 + 1, 1, 0, 36 * 1024 * 1024));
    }
    for e in 0..8u8 {
        raptor.push(single_core(16 + e, 0, 0, 36 * 1024 * 1024));
    }
    // i9-12900K class, 8 P-cores with SMT and 8 E-cores in one L3 domain.
    let hybrid = HybridTopology::from_cores(&raptor, 0x00FF_FFFF).unwrap();
    assert_eq!(hybrid.tier_mask(HybridTier::TierA), 0x0000_FFFF);
    assert_eq!(hybrid.tier_mask(HybridTier::TierC), 0x00FF_0000);
    let plan = SmtPlan::from_cores(&raptor, 0x00FF_FFFF).expect("8P+8E hybrid");
    assert_eq!(plan.kind, SmtTopologyKind::Hybrid);
    assert_eq!(plan.critical_tick_lps, vec![0, 4, 8, 12]);
    assert_eq!(plan.critical_render_lps, vec![2, 6, 10, 14]);
    assert_eq!(plan.background_lps, (16..24u8).collect::<Vec<_>>());

    let mut arrow = Vec::new();
    for p in 0..8u8 {
        arrow.push(single_core(p, 1, 0, 36 * 1024 * 1024));
    }
    for e in 0..16u8 {
        arrow.push(single_core(8 + e, 0, 0, 36 * 1024 * 1024));
    }
    let plan_arl = SmtPlan::from_cores(&arrow, 0x00FF_FFFF).expect("Arrow Lake hybrid");
    assert_eq!(plan_arl.kind, SmtTopologyKind::Hybrid);
    assert_eq!(plan_arl.critical_tick_lps, vec![0, 2, 4, 6]);
    assert_eq!(plan_arl.critical_render_lps, vec![1, 3, 5, 7]);
    assert_eq!(plan_arl.background_lps, (8..24u8).collect::<Vec<_>>());

    let split_hybrid = vec![
        smt_core(0, 1, 1, 0, 64 * 1024 * 1024),
        smt_core(2, 3, 1, 1, 32 * 1024 * 1024),
        smt_core(4, 5, 1, 1, 32 * 1024 * 1024),
        smt_core(6, 7, 1, 1, 32 * 1024 * 1024),
        single_core(8, 0, 1, 32 * 1024 * 1024),
        single_core(9, 0, 1, 32 * 1024 * 1024),
    ];
    let split =
        SmtPlan::from_cores(&split_hybrid, 0x03FF).expect("two or more P-cores share a domain");
    assert_eq!(split.critical_tick_lps, vec![2, 6]);
    assert_eq!(split.critical_render_lps, vec![4]);

    let two_p_cores: Vec<_> = [raptor[0].clone(), raptor[1].clone()]
        .into_iter()
        .chain(raptor[8..].iter().cloned())
        .collect();
    let plan =
        SmtPlan::from_cores(&two_p_cores, 0x00FF_FFFF).expect("two P-cores plus E-cores");
    assert_eq!(plan.critical_tick_lps, vec![0]);
    assert_eq!(plan.critical_render_lps, vec![2]);
}

#[test]
fn hybrid_excludes_l3_less_lpe_cores_from_all_tiers() {
    let cores = build_cores_from_masks(
        &[
            (1, 0x03),
            (1, 0x0c),
            (0, 0x10),
            (0, 0x20),
            (0, 0x40),
            (0, 0x80),
        ],
        &[(24 * 1024 * 1024, 0x0f)],
    )
    .unwrap();
    let topo = HybridTopology::from_cores(&cores, 0xff).unwrap();
    assert!(topo.is_hybrid);
    assert_eq!(topo.p_lps, [0, 1, 2, 3]);
    assert!(topo.ring_e_lps.is_empty());
    assert_eq!(topo.lpe_lps, [4, 5, 6, 7]);
    for tier in [HybridTier::TierA, HybridTier::TierB, HybridTier::TierC] {
        assert_eq!(topo.tier_mask(tier) & topo.lpe_mask, 0);
        assert_eq!(topo.tier_lps(tier), [0, 1, 2, 3]);
    }
    let plan = SmtPlan::from_cores(&cores, 0xff).unwrap();
    assert_eq!(plan.critical_tick_lps, [0]);
    assert_eq!(plan.critical_render_lps, [2]);
    assert_eq!(plan.background_lps, [0, 1, 2, 3]);
}

fn encode_lpi_cores(entries: &[(u8, u64)]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(entries.len() * 48);
    for &(eff, mask) in entries {
        let mut rec = [0u8; 48];
        rec[0..4].copy_from_slice(&RELATION_PROCESSOR_CORE.to_le_bytes());
        rec[4..8].copy_from_slice(&48u32.to_le_bytes());
        rec[9] = eff;
        rec[30..32].copy_from_slice(&1u16.to_le_bytes());
        rec[32..40].copy_from_slice(&mask.to_le_bytes());
        rec[40..42].copy_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&rec);
    }
    buf
}

fn encode_lpi_l3_caches(caches: &[(u32, u64)]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(caches.len() * 56);
    for &(size, mask) in caches {
        let mut rec = [0u8; 56];
        rec[0..4].copy_from_slice(&RELATION_CACHE.to_le_bytes());
        rec[4..8].copy_from_slice(&56u32.to_le_bytes());
        rec[8] = 3;
        rec[12..16].copy_from_slice(&size.to_le_bytes());
        rec[38..40].copy_from_slice(&1u16.to_le_bytes());
        rec[40..48].copy_from_slice(&mask.to_le_bytes());
        rec[48..50].copy_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&rec);
    }
    buf
}

fn encode_cpuset_inventory(count: u8) -> Vec<u8> {
    let mut buf = Vec::with_capacity(usize::from(count) * 32);
    for lp in 0..count {
        let mut rec = [0u8; 32];
        rec[0..4].copy_from_slice(&32u32.to_le_bytes());
        rec[4..8].copy_from_slice(&CPUSET_TYPE_INFO.to_le_bytes());
        rec[8..12].copy_from_slice(&(256u32 + u32::from(lp)).to_le_bytes());
        rec[12..14].copy_from_slice(&0u16.to_le_bytes());
        rec[14] = lp;
        rec[19] = 0x00;
        buf.extend_from_slice(&rec);
    }
    buf
}

#[test]
fn synthetic_hybrid_and_amd_topologies_lpi_and_cpuset() {
    // 1. Core Ultra 9 185H: 6P/12T (non-contiguous LPs 0-1, 10-19) + 8E (2-9) + 2LP-E (20-21)
    let u185h_cores = [
        (1u8, 0b11u64),
        (0, 1u64 << 2),
        (0, 1u64 << 3),
        (0, 1u64 << 4),
        (0, 1u64 << 5),
        (0, 1u64 << 6),
        (0, 1u64 << 7),
        (0, 1u64 << 8),
        (0, 1u64 << 9),
        (1, 0b11u64 << 10),
        (1, 0b11u64 << 12),
        (1, 0b11u64 << 14),
        (1, 0b11u64 << 16),
        (1, 0b11u64 << 18),
        (0, 1u64 << 20),
        (0, 1u64 << 21),
    ];
    let u185h_l3 = [(24 * 1024 * 1024u32, (1u64 << 20) - 1)];
    let core_bytes = encode_lpi_cores(&u185h_cores);
    let cache_bytes = encode_lpi_l3_caches(&u185h_l3);
    let all_22 = (1u64 << 22) - 1;
    let topo = HybridTopology::from_lpi_bytes(&core_bytes, &cache_bytes, 0, all_22)
        .expect("185H topology");
    let inv = parse_cpuset_records(&encode_cpuset_inventory(22), 0).expect("185H cpusets");
    assert_eq!(inv.eligible_mask, all_22);
    assert!(topo.is_hybrid);
    assert_eq!(topo.p_phys_cores, 6);
    assert_eq!(
        topo.p_lps,
        vec![0, 1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    );
    assert_eq!(topo.ring_e_lps, vec![2, 3, 4, 5, 6, 7, 8, 9]);
    assert_eq!(topo.lpe_lps, vec![20, 21]);
    assert_eq!(
        topo.tier_mask(HybridTier::TierA),
        topo.p_mask | topo.ring_e_mask
    );
    assert_eq!(
        topo.tier_mask(HybridTier::TierB),
        topo.p_mask | topo.ring_e_mask
    );
    assert_eq!(topo.tier_lps(HybridTier::TierC), topo.ring_e_lps);
    assert_eq!(topo.tier_mask(HybridTier::TierA) & topo.lpe_mask, 0);
    assert_eq!(topo.tier_mask(HybridTier::TierB) & topo.lpe_mask, 0);
    assert_eq!(topo.tier_mask(HybridTier::TierC) & topo.lpe_mask, 0);
    let parsed_cores = build_cores_from_masks(
        &parse_lpi_core_records(&core_bytes, 0).unwrap(),
        &parse_lpi_l3_cache_records(&cache_bytes, 0).unwrap(),
    )
    .unwrap();
    let plan = SmtPlan::from_cores(&parsed_cores, all_22).expect("185H SmtPlan");
    assert_eq!(plan.kind, SmtTopologyKind::Hybrid);
    assert_eq!(plan.critical_tick_lps, vec![0, 12, 16]);
    assert_eq!(plan.critical_render_lps, vec![10, 14, 18]);
    assert_eq!(plan.background_lps, vec![2, 3, 4, 5, 6, 7, 8, 9]);
    assert!(!plan.background_lps.contains(&20) && !plan.background_lps.contains(&21));
    assert_eq!(
        resolve_effective_mode(SmtPolicyMode::HybridAuto, Some(&plan)),
        SmtPolicyMode::Full
    );

    // 2. Core Ultra 9 285K: 8P/8T (no SMT) + 16E/16T
    let mut u285k_cores = Vec::new();
    for p in 0..8u8 {
        u285k_cores.push((1u8, 1u64 << p));
    }
    for e in 0..16u8 {
        u285k_cores.push((0u8, 1u64 << (8 + e)));
    }
    let all_24 = (1u64 << 24) - 1;
    let topo_285k = HybridTopology::from_lpi_bytes(
        &encode_lpi_cores(&u285k_cores),
        &encode_lpi_l3_caches(&[(36 * 1024 * 1024, all_24)]),
        0,
        all_24,
    )
    .expect("285K topology");
    assert!(topo_285k.is_hybrid);
    assert_eq!(topo_285k.p_phys_cores, 8);
    assert_eq!(topo_285k.p_lps.len(), 8);
    assert_eq!(topo_285k.ring_e_lps.len(), 16);
    assert!(topo_285k.lpe_lps.is_empty());
    assert_eq!(
        topo_285k.tier_lps(HybridTier::TierC),
        (8..24u8).collect::<Vec<_>>()
    );

    // 3. Core Ultra 5 245K: 6P/6T (no SMT) + 8E/8T
    let mut u245k_cores = Vec::new();
    for p in 0..6u8 {
        u245k_cores.push((1u8, 1u64 << p));
    }
    for e in 0..8u8 {
        u245k_cores.push((0u8, 1u64 << (6 + e)));
    }
    let all_14 = (1u64 << 14) - 1;
    let topo_245k = HybridTopology::from_lpi_bytes(
        &encode_lpi_cores(&u245k_cores),
        &encode_lpi_l3_caches(&[(24 * 1024 * 1024, all_14)]),
        0,
        all_14,
    )
    .expect("245K topology");
    assert!(topo_245k.is_hybrid);
    assert_eq!(topo_245k.p_phys_cores, 6);
    assert_eq!(topo_245k.p_lps.len(), 6);
    assert_eq!(topo_245k.ring_e_lps.len(), 8);
    assert!(topo_245k.lpe_lps.is_empty());
    assert_eq!(
        topo_245k.tier_lps(HybridTier::TierC),
        (6..14u8).collect::<Vec<_>>()
    );

    // 4. Intel Core i5-13400: 6P/12T + 4E/4T
    let mut i5_13400_cores = Vec::new();
    for p in 0..6u8 {
        i5_13400_cores.push((1u8, 0b11u64 << (p * 2)));
    }
    for e in 0..4u8 {
        i5_13400_cores.push((0u8, 1u64 << (12 + e)));
    }
    let all_16 = (1u64 << 16) - 1;
    let topo_13400 = HybridTopology::from_lpi_bytes(
        &encode_lpi_cores(&i5_13400_cores),
        &encode_lpi_l3_caches(&[(20 * 1024 * 1024, all_16)]),
        0,
        all_16,
    )
    .expect("i5-13400 topology");
    assert!(topo_13400.is_hybrid);
    assert_eq!(topo_13400.p_phys_cores, 6);
    assert_eq!(topo_13400.p_lps.len(), 12);
    assert_eq!(topo_13400.ring_e_lps, vec![12, 13, 14, 15]);
    assert!(topo_13400.lpe_lps.is_empty());
    assert_eq!(topo_13400.tier_lps(HybridTier::TierC), vec![12, 13, 14, 15]);

    // 5. Ryzen 9 9950X3D (2-CCD: 16T 96 MiB X3D + 16T 32 MiB freq) -> NOT hybrid, stays Prio!
    let r9950_cores: Vec<(u8, u64)> = (0..16u8).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
    let r9950_l3 = [
        (96 * 1024 * 1024u32, 0x0000_FFFFu64),
        (32 * 1024 * 1024u32, 0xFFFF_0000u64),
    ];
    let r9950_cb = encode_lpi_cores(&r9950_cores);
    let r9950_lb = encode_lpi_l3_caches(&r9950_l3);
    let topo_9950 = HybridTopology::from_lpi_bytes(&r9950_cb, &r9950_lb, 0, 0xFFFF_FFFF)
        .expect("9950X3D topology");
    assert!(!topo_9950.is_hybrid);
    let plan_9950 = SmtPlan::from_cores(
        &build_cores_from_masks(
            &parse_lpi_core_records(&r9950_cb, 0).unwrap(),
            &parse_lpi_l3_cache_records(&r9950_lb, 0).unwrap(),
        )
        .unwrap(),
        0xFFFF_FFFF,
    )
    .expect("9950X3D SmtPlan");
    assert_eq!(plan_9950.kind, SmtTopologyKind::MultiCcd);
    assert_eq!(
        resolve_effective_mode(SmtPolicyMode::HybridAuto, Some(&plan_9950)),
        SmtPolicyMode::Prio
    );

    // 6. Ryzen 7 9800X3D (1-CCD: 8C/16T 96 MiB X3D) -> NOT hybrid, stays Prio!
    let r9800_cores: Vec<(u8, u64)> = (0..8u8).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
    let r9800_l3 = [(96 * 1024 * 1024u32, 0xFFFFu64)];
    let r9800_cb = encode_lpi_cores(&r9800_cores);
    let r9800_lb = encode_lpi_l3_caches(&r9800_l3);
    let topo_9800 = HybridTopology::from_lpi_bytes(&r9800_cb, &r9800_lb, 0, 0xFFFF)
        .expect("9800X3D topology");
    assert!(!topo_9800.is_hybrid);
    let plan_9800 = SmtPlan::from_cores(
        &build_cores_from_masks(
            &parse_lpi_core_records(&r9800_cb, 0).unwrap(),
            &parse_lpi_l3_cache_records(&r9800_lb, 0).unwrap(),
        )
        .unwrap(),
        0xFFFF,
    )
    .expect("9800X3D SmtPlan");
    assert_eq!(plan_9800.kind, SmtTopologyKind::SingleCcdSmt);
    assert_eq!(
        resolve_effective_mode(SmtPolicyMode::HybridAuto, Some(&plan_9800)),
        SmtPolicyMode::Prio
    );
}

const MIB: u64 = 1024 * 1024;

/// 16C/32T dual-CCD: cores 0..8 on L3 domain 0, cores 8..16 on domain 1.
fn dual_ccd(ccd0_l3: u64, ccd1_l3: u64) -> Vec<PhysicalCore> {
    (0..16u8)
        .map(|c| {
            let (dom, size) = if c < 8 { (0, ccd0_l3) } else { (1, ccd1_l3) };
            smt_core(c * 2, c * 2 + 1, 0, dom, size)
        })
        .collect()
}

#[test]
fn ccd_layout_detects_dual_ccd_x3d_vcache_domain() {
    // Ryzen 9 9950X3D / 7950X3D: V-Cache on CCD0.
    let r9950x3d = dual_ccd(96 * MIB, 32 * MIB);
    let layout = ccd_layout_from_cores(&r9950x3d).expect("9950X3D layout");
    assert_eq!(
        layout,
        CcdLayout::Asymmetric {
            vcache: 0x0000_FFFF,
            vcache_size: 96 * MIB,
            other: 0xFFFF_0000,
            other_size: 32 * MIB,
        }
    );
    assert_eq!(layout.as_str(), "multi-ccd-x3d");
    assert_eq!(layout.frame_domain(), Some(0x0000_FFFF));
    assert_eq!(layout.background_domain(), Some(0xFFFF_0000));

    // The same from raw RelationCache records, in either report order.
    let fast = 0xFFFF_FFFF;
    for caches in [
        [(96 * MIB, 0x0000_FFFF), (32 * MIB, 0xFFFF_0000)],
        [(32 * MIB, 0xFFFF_0000), (96 * MIB, 0x0000_FFFF)],
    ] {
        assert_eq!(classify_ccd_layout(&caches, fast), Some(layout));
    }

    // V-Cache die on CCD1: frame domain follows the larger L3, not CCD0.
    let swapped = ccd_layout_from_cores(&dual_ccd(32 * MIB, 96 * MIB)).unwrap();
    assert_eq!(swapped.frame_domain(), Some(0xFFFF_0000));
    assert_eq!(swapped.background_domain(), Some(0x0000_FFFF));

    // The canonical SmtPlan agrees: critical on the V-Cache CCD, background
    // on the frequency CCD, never mixed.
    let plan = SmtPlan::from_cores(&r9950x3d, 0xFFFF_FFFF).expect("9950X3D plan");
    assert_eq!(plan.kind, SmtTopologyKind::MultiCcd);
    assert_eq!(plan.critical_tick_lps, vec![0, 4, 8, 12]);
    assert_eq!(plan.critical_render_lps, vec![2, 6, 10, 14]);
    assert_eq!(plan.background_lps, (16..32u8).collect::<Vec<_>>());
    let vcache = layout.frame_domain().unwrap();
    for &lp in plan
        .critical_tick_lps
        .iter()
        .chain(&plan.critical_render_lps)
    {
        assert_ne!(
            vcache & (1 << lp),
            0,
            "critical LP {lp} must be on the V-Cache CCD"
        );
    }
    for &lp in &plan.background_lps {
        assert_eq!(
            vcache & (1 << lp),
            0,
            "background LP {lp} must stay off the V-Cache CCD"
        );
    }
    // hybrid-auto still only tiers priorities on homogeneous Ryzen.
    assert_eq!(
        resolve_effective_mode(SmtPolicyMode::HybridAuto, Some(&plan)),
        SmtPolicyMode::Prio
    );
}

#[test]
fn ccd_layout_symmetric_single_and_hybrid_hosts() {
    // Ryzen 9 9950X: two equal 32 MiB CCDs.
    let r9950x = ccd_layout_from_cores(&dual_ccd(32 * MIB, 32 * MIB)).unwrap();
    assert_eq!(
        r9950x,
        CcdLayout::Symmetric {
            domains: 2,
            first: 0x0000_FFFF,
            other: 0xFFFF_0000
        }
    );
    assert_eq!(r9950x.as_str(), "multi-ccd");

    // Ryzen 7 9800X3D / 7800X3D: one 96 MiB CCD.
    let r9800x3d: Vec<PhysicalCore> = (0..8u8)
        .map(|c| smt_core(c * 2, c * 2 + 1, 0, 0, 96 * MIB))
        .collect();
    let single = ccd_layout_from_cores(&r9800x3d).unwrap();
    assert_eq!(single, CcdLayout::Single);
    assert_eq!(single.as_str(), "single-l3");
    assert_eq!(
        (single.frame_domain(), single.background_domain()),
        (None, None)
    );
    assert_eq!(
        SmtPlan::from_cores(&r9800x3d, 0xFFFF).unwrap().kind,
        SmtTopologyKind::SingleCcdSmt
    );

    // Intel 8P/16T + 16E (i9-13900K class): one ring L3, only P-cores are fast.
    let mut intel: Vec<PhysicalCore> = (0..8u8)
        .map(|c| smt_core(c * 2, c * 2 + 1, 1, 0, 36 * MIB))
        .collect();
    intel.extend((16..32u8).map(|lp| single_core(lp, 0, 0, 36 * MIB)));
    assert_eq!(ccd_layout_from_cores(&intel), Some(CcdLayout::Single));
    assert_eq!(
        classify_ccd_layout(&[(36 * MIB, 0xFFFF_FFFF)], 0xFFFF),
        Some(CcdLayout::Single)
    );
    let plan = SmtPlan::from_cores(&intel, 0xFFFF_FFFF).expect("8P+16E plan");
    assert_eq!(plan.kind, SmtTopologyKind::Hybrid);
    assert_eq!(plan.background_lps, (16..32u8).collect::<Vec<_>>());
    assert_eq!(
        resolve_effective_mode(SmtPolicyMode::HybridAuto, Some(&plan)),
        SmtPolicyMode::Full
    );
    let topo = HybridTopology::from_cores(&intel, 0xFFFF_FFFF).unwrap();
    assert_eq!(topo.tier_mask(HybridTier::TierA), 0xFFFF);
    assert_eq!(topo.tier_mask(HybridTier::TierC), 0xFFFF_0000);
}

#[test]
fn ccd_layout_rejects_incomplete_or_inconsistent_l3_records() {
    let fast = 0xFFFF_FFFF;
    assert_eq!(classify_ccd_layout(&[], fast), None);
    assert_eq!(classify_ccd_layout(&[(32 * MIB, 0xFFFF)], 0), None);
    // A CCD without an L3 record cannot be partitioned.
    assert_eq!(classify_ccd_layout(&[(96 * MIB, 0x0000_FFFF)], fast), None);
    // Partially overlapping L3 records.
    assert_eq!(
        classify_ccd_layout(&[(96 * MIB, 0x00FF_FFFF), (32 * MIB, 0xFFFF_0000)], fast),
        None
    );
    // Zero-sized records are ignored; duplicates of one mask collapse.
    assert_eq!(
        classify_ccd_layout(
            &[
                (0, 0xFFFF_FFFF),
                (96 * MIB, 0xFFFF),
                (96 * MIB, 0xFFFF),
                (32 * MIB, 0xFFFF_0000)
            ],
            fast
        ),
        ccd_layout_from_cores(&dual_ccd(96 * MIB, 32 * MIB))
    );
    // Slow processors outside the fast mask never form a CCD of their own.
    assert_eq!(
        classify_ccd_layout(&[(36 * MIB, 0xFFFF), (4 * MIB, 0xFFFF_0000)], 0xFFFF),
        Some(CcdLayout::Single)
    );
    // L3-less cores give no layout.
    let flat: Vec<PhysicalCore> = (0..8u8).map(|c| single_core(c, 0, 0, 0)).collect();
    assert_eq!(ccd_layout_from_cores(&flat), None);
}

#[test]
fn topology_4c_and_missing_l3_gracefully_noop() {
    let cores_4c4t: Vec<PhysicalCore> = (0..4u8)
        .map(|c| single_core(c, 0, 0, 8 * 1024 * 1024))
        .collect();
    assert_eq!(SmtPlan::from_cores(&cores_4c4t, 0x0F), None);

    let cores_4c8t: Vec<PhysicalCore> = (0..4u8)
        .map(|c| smt_core(c * 2, c * 2 + 1, 0, 0, 16 * 1024 * 1024))
        .collect();
    assert_eq!(SmtPlan::from_cores(&cores_4c8t, 0xFF), None);

    let flat: Vec<PhysicalCore> = (0..8u8).map(|c| single_core(c, 0, 0, 0)).collect();
    assert_eq!(SmtPlan::from_cores(&flat, 0xFF), None);

    let no_l3_smt: Vec<PhysicalCore> = (0..8u8)
        .map(|c| smt_core(c * 2, c * 2 + 1, 0, 0, 0))
        .collect();
    assert_eq!(SmtPlan::from_cores(&no_l3_smt, 0xFFFF), None);
}

#[test]
fn build_cores_from_masks_enforces_disjoint_cores_and_exact_unambiguous_l3() {
    let core_entries: Vec<(u8, u64)> = (0..16u64).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
    let l3_caches = [
        (96 * 1024 * 1024, 0x0000_FFFFu64),
        (32 * 1024 * 1024, 0xFFFF_0000u64),
    ];
    let built = build_cores_from_masks(&core_entries, &l3_caches).expect("valid dual-CCD");
    assert_eq!(built.len(), 16);

    let partial_l3 = [(96 * 1024 * 1024, 0x5555_5555u64)];
    assert_eq!(build_cores_from_masks(&core_entries, &partial_l3), None);

    let overlapping_l3 = [
        (96 * 1024 * 1024, 0x0003_FFFFu64),
        (32 * 1024 * 1024, 0xFFFF_0000u64),
    ];
    assert_eq!(build_cores_from_masks(&core_entries, &overlapping_l3), None);

    let bad_cores = [(0u8, 0b0011u64), (0u8, 0b0110u64)];
    assert_eq!(
        build_cores_from_masks(&bad_cores, &[(32 * 1024 * 1024, 0xFu64)]),
        None
    );
}

#[test]
fn lpi_and_cpuset_parsers_validate_lengths_duplicates_parked_and_reserved() {
    let mut core_buf = vec![0u8; 96];
    for (i, mask) in [0b0011u64, 0b1100u64].into_iter().enumerate() {
        let off = i * 48;
        core_buf[off..off + 4].copy_from_slice(&RELATION_PROCESSOR_CORE.to_le_bytes());
        core_buf[off + 4..off + 8].copy_from_slice(&48u32.to_le_bytes());
        core_buf[off + 9] = 1;
        core_buf[off + 30..off + 32].copy_from_slice(&1u16.to_le_bytes());
        core_buf[off + 32..off + 40].copy_from_slice(&mask.to_le_bytes());
        core_buf[off + 40..off + 42].copy_from_slice(&0u16.to_le_bytes());
    }
    assert_eq!(
        parse_lpi_core_records(&core_buf, 0),
        Some(vec![(1, 0b0011), (1, 0b1100)])
    );
    assert_eq!(parse_lpi_core_records(&core_buf[..80], 0), None);

    let mut cache_buf = vec![0u8; 56];
    cache_buf[0..4].copy_from_slice(&RELATION_CACHE.to_le_bytes());
    cache_buf[4..8].copy_from_slice(&56u32.to_le_bytes());
    cache_buf[8] = 3;
    cache_buf[12..16].copy_from_slice(&(96u32 * 1024 * 1024).to_le_bytes());
    cache_buf[38..40].copy_from_slice(&1u16.to_le_bytes());
    cache_buf[40..48].copy_from_slice(&0xFFFFu64.to_le_bytes());
    cache_buf[48..50].copy_from_slice(&0u16.to_le_bytes());
    assert_eq!(
        parse_lpi_l3_cache_records(&cache_buf, 0),
        Some(vec![(96 * 1024 * 1024, 0xFFFF)])
    );
    cache_buf[38..40].copy_from_slice(&0u16.to_le_bytes());
    assert_eq!(
        parse_lpi_l3_cache_records(&cache_buf, 0),
        Some(vec![(96 * 1024 * 1024, 0xFFFF)])
    );
    cache_buf[38..40].copy_from_slice(&2u16.to_le_bytes());
    assert_eq!(parse_lpi_l3_cache_records(&cache_buf, 0), None);

    let push_cs = |buf: &mut Vec<u8>, id: u32, lp: u8, flags: u8| {
        let mut rec = [0u8; 32];
        rec[0..4].copy_from_slice(&32u32.to_le_bytes());
        rec[4..8].copy_from_slice(&CPUSET_TYPE_INFO.to_le_bytes());
        rec[8..12].copy_from_slice(&id.to_le_bytes());
        rec[12..14].copy_from_slice(&0u16.to_le_bytes());
        rec[14] = lp;
        rec[19] = flags;
        buf.extend_from_slice(&rec);
    };
    let mut cs_buf = Vec::new();
    push_cs(&mut cs_buf, 256, 0, 0x00);
    push_cs(&mut cs_buf, 257, 1, 0x02); // Allocated to other -> excluded
    push_cs(&mut cs_buf, 258, 2, 0x06); // Allocated to target -> included
    push_cs(&mut cs_buf, 259, 3, 0x01); // Parked -> excluded from eligible_mask
    let inv = parse_cpuset_records(&cs_buf, 0).expect("valid cpuset stream");
    assert_eq!(inv.eligible_mask, (1u64 << 0) | (1u64 << 2));
    assert_eq!(inv.parked_mask, 1u64 << 3);
    assert_eq!(&inv.available_ids[..4], &[256, 0, 258, 259]);

    // Conflicting duplicate LP record (both eligible and parked for LP 0) must be rejected!
    let mut dup_lp = Vec::new();
    push_cs(&mut dup_lp, 256, 0, 0x00);
    push_cs(&mut dup_lp, 260, 0, 0x01);
    assert_eq!(parse_cpuset_records(&dup_lp, 0), None);

    // Duplicate CPU-set ID across two distinct LPs must be rejected!
    let mut dup_id = Vec::new();
    push_cs(&mut dup_id, 256, 0, 0x00);
    push_cs(&mut dup_id, 256, 1, 0x00);
    assert_eq!(parse_cpuset_records(&dup_id, 0), None);
}

#[test]
fn hardware_classes_are_classified_before_process_affinity_filtering() {
    // Core Ultra 9 185H: 6P/12T (0-1, 10-19) + 8E (2-9) + 2LP-E (20-21)
    let u185h_cores = [
        (1u8, 0b11u64),
        (0, 1u64 << 2),
        (0, 1u64 << 3),
        (0, 1u64 << 4),
        (0, 1u64 << 5),
        (0, 1u64 << 6),
        (0, 1u64 << 7),
        (0, 1u64 << 8),
        (0, 1u64 << 9),
        (1, 0b11u64 << 10),
        (1, 0b11u64 << 12),
        (1, 0b11u64 << 14),
        (1, 0b11u64 << 16),
        (1, 0b11u64 << 18),
        (0, 1u64 << 20),
        (0, 1u64 << 21),
    ];
    let u185h_l3 = [(24 * 1024 * 1024u64, (1u64 << 20) - 1)];
    let ring_e_mask = 0xFFu64 << 2;
    let lpe_mask = (1u64 << 20) | (1u64 << 21);

    // Mask off ALL P-cores, leaving Ring-E + LP-E. Must NOT promote Ring-E to P!
    let no_p_mask = ring_e_mask | lpe_mask;
    let topo_no_p = HybridTopology::from_masks(&u185h_cores, &u185h_l3, no_p_mask)
        .expect("hybrid topology remains hybrid when P-cores masked");
    assert!(topo_no_p.is_hybrid);
    assert_eq!(topo_no_p.p_phys_cores, 0);
    assert_eq!(topo_no_p.p_mask, 0);
    assert_eq!(topo_no_p.ring_e_mask, ring_e_mask);
    assert_eq!(topo_no_p.lpe_mask, lpe_mask);
    assert_eq!(topo_no_p.tier_mask(HybridTier::TierA), ring_e_mask);
    assert_eq!(topo_no_p.tier_mask(HybridTier::TierB), ring_e_mask);
    assert_eq!(topo_no_p.tier_mask(HybridTier::TierC), ring_e_mask);

    let parsed = build_cores_from_masks(&u185h_cores, &u185h_l3).unwrap();
    assert_eq!(
        SmtPlan::from_cores(&parsed, no_p_mask),
        None,
        "SmtPlan must not promote Ring-E to P when P-cores are masked off"
    );

    // Mask down to ONLY LP-E cores: must NOT report homogeneous or yield any eligible tier.
    let topo_lpe_only = HybridTopology::from_masks(&u185h_cores, &u185h_l3, lpe_mask)
        .expect("LP-E-only subset stays classified as hybrid");
    assert!(topo_lpe_only.is_hybrid);
    assert_eq!(topo_lpe_only.p_mask, 0);
    assert_eq!(topo_lpe_only.ring_e_mask, 0);
    assert_eq!(topo_lpe_only.lpe_mask, lpe_mask);
    assert_eq!(topo_lpe_only.tier_mask(HybridTier::TierA), 0);
    assert_eq!(topo_lpe_only.tier_mask(HybridTier::TierB), 0);
    assert_eq!(topo_lpe_only.tier_mask(HybridTier::TierC), 0);
    assert_eq!(SmtPlan::from_cores(&parsed, lpe_mask), None);

    // Incomplete hybrid topology where max-class P cores lack an L3 cache record must be rejected.
    let incomplete_cores = [
        (1u8, 0b11u64),
        (1, 0b11u64 << 2),
        (0, 1u64 << 4),
        (0, 1u64 << 5),
    ];
    assert_eq!(
        HybridTopology::from_masks(&incomplete_cores, &[], 0x3F),
        None,
        "L3-less max-class cores must never leak into Tier A"
    );
}

#[test]
fn intersect_live_cpuset_mask_never_widens_restrictions_and_intersects_dpc_shield() {
    let tier_a = 0b1111_1111u64; // LPs 0..7
    let proc_mask = 0b1111_1111u64;
    let thread_mask = 0b1111_1100u64; // thread hard-restricted off LPs 0..1
    let eligible_mask = 0b0111_1111u64; // LP 7 parked/reserved
    let proc_default_cpuset = 0b0011_1111u64; // inherited process-default restricts to LPs 0..5

    let eff = intersect_live_cpuset_mask(
        tier_a,
        proc_mask,
        thread_mask,
        eligible_mask,
        proc_default_cpuset,
    );
    assert_eq!(eff, 0b0011_1100u64, "must intersect all live constraints");

    // Subsequent DPC shield excluding core 0 (LPs 0..1) applied over existing Tier A (LPs 0..3)
    // keeps intersection inside Tier A rather than widening to Ring-E!
    let existing_tier_a = 0b0000_1111u64;
    let dpc_shield = 0b1111_1100u64;
    let shielded =
        intersect_live_cpuset_mask(dpc_shield, 0xFFFF, 0xFFFF, 0xFFFF, existing_tier_a);
    assert_eq!(shielded, 0b0000_1100u64);
}

#[test]
fn soft_placement_preserves_hard_affinity_and_restores_selection() {
    // Isolate this temporary selection from the test runner's own thread.
    std::thread::spawn(|| {
        let CanonicalLookup::Ready(canon) = canonical_policy() else {
            return;
        };
        let thread = unsafe { GetCurrentThread() };
        let before = query_thread_group_affinity(thread).unwrap();
        let original = query_thread_selected_cpusets(thread).unwrap();
        let candidates: Vec<_> = (0..64).collect();
        let (outcome, selected) = select_cpu_sets(
            canon.primary_group,
            thread,
            &candidates,
            "test worker",
            None,
            false,
        );
        if outcome == PlacementOutcome::TemporarilyIneligible {
            return;
        }
        let selected = selected.expect("eligible worker accepts soft placement");
        assert!(same_cpu_sets(
            &query_thread_selected_cpusets(thread).unwrap(),
            &selected.ids
        ));
        assert_eq!(query_thread_group_affinity(thread), Some(before));
        assert!(restore_prior_cpuset(&selected));
        assert!(same_cpu_sets(
            &query_thread_selected_cpusets(thread).unwrap(),
            &original
        ));
    })
    .join()
    .unwrap();
}

#[test]
fn priority_only_restores_the_former_owner_on_cross_thread_handoff() {
    use std::sync::{Arc, mpsc::channel};

    let role = Arc::new(Mutex::new(None));
    let old_role = Arc::clone(&role);
    let (claimed, wait_claimed) = channel();
    let (handed_off, wait_handoff) = channel();
    let first = std::thread::spawn(move || {
        let thread = unsafe { GetCurrentThread() };
        assert_ne!(unsafe { SetThreadPriority(thread, 0) }, 0);
        claim_critical_role(
            &mut old_role.lock().unwrap(),
            unsafe { GetCurrentThreadId() },
            ThreadRole::CriticalRender,
            "RENDER",
            false,
        );
        claimed.send(unsafe { GetThreadPriority(thread) }).unwrap();
        wait_handoff.recv().unwrap();
        unsafe { GetThreadPriority(thread) }
    });

    assert_eq!(wait_claimed.recv().unwrap(), THREAD_PRIORITY_ABOVE_NORMAL);
    claim_critical_role(
        &mut role.lock().unwrap(),
        unsafe { GetCurrentThreadId() },
        ThreadRole::CriticalRender,
        "RENDER",
        false,
    );
    handed_off.send(()).unwrap();
    assert_eq!(first.join().unwrap(), 0);
    assert!(release_owner(&mut role.lock().unwrap()));
}
#[test]
fn background_priority_is_restored_on_job_exit() {
    let thread = unsafe { GetCurrentThread() };
    assert_ne!(unsafe { SetThreadPriority(thread, 0) }, 0);
    let policy = BackgroundThreadPolicy {
        prior: None,
        prior_priority: enter_background_priority(),
        _thread_local: PhantomData,
    };
    assert_eq!(
        unsafe { GetThreadPriority(thread) },
        THREAD_PRIORITY_BELOW_NORMAL
    );
    drop(policy);
    assert_eq!(unsafe { GetThreadPriority(thread) }, 0);
}

// Adapted from larp-more-better v0.7.0 (862f596), GPL-3.0-or-later.
#[test]
fn cpu_vendor_and_intel_long_pause_classification() {
    assert_eq!(CpuVendor::from_cpuid_vendor(b"GenuineIntel"), CpuVendor::Intel);
    assert_eq!(CpuVendor::from_cpuid_vendor(b"AuthenticAMD"), CpuVendor::Amd);
    assert_eq!(CpuVendor::from_cpuid_vendor(b"OtherVendor!"), CpuVendor::Other);

    // Intel Family 6 extended model encoded into CPUID leaf 1 EAX.
    let fam6 =
        |model: u32| -> u32 { (6u32 << 8) | ((model & 0xF) << 4) | (((model >> 4) & 0xF) << 16) };
    // AMD Zen 5 must never be classified as Intel long-PAUSE.
    assert!(!is_intel_hybrid_or_12th_plus(CpuVendor::Amd, false, 0x00B4_0F40, 0));
    assert!(!is_intel_hybrid_or_12th_plus(CpuVendor::Amd, true, 0x00B4_0F40, 1 << 15));
    // Intel 10th/11th gen non-hybrid (Comet Lake 0xA5, Rocket Lake 0xA7).
    assert!(!is_intel_hybrid_or_12th_plus(CpuVendor::Intel, false, fam6(0xA5), 0));
    assert!(!is_intel_hybrid_or_12th_plus(CpuVendor::Intel, false, fam6(0xA7), 0));
    // Intel 12th+ gen & hybrids (Alder/Raptor/Meteor/Arrow/Lunar Lake).
    for model in [0x97, 0x9A, 0xB7, 0xBA, 0xBF, 0xAA, 0xC5, 0xC6, 0xBD] {
        assert!(
            is_intel_hybrid_or_12th_plus(CpuVendor::Intel, false, fam6(model), 0),
            "model {model:#x}"
        );
    }
    assert!(is_intel_hybrid_or_12th_plus(CpuVendor::Intel, true, fam6(0xA7), 0));
    assert!(is_intel_hybrid_or_12th_plus(CpuVendor::Intel, false, fam6(0xA7), 1 << 15));

    assert_eq!(pause_calibrated_spins(0), 0);
    // The host answer is self-consistent with the vendor gate.
    if cpu_vendor() != CpuVendor::Intel {
        assert!(!is_intel_long_pause_cpu());
        assert_eq!(pause_calibrated_spins(1024), 1024);
    } else if is_intel_long_pause_cpu() {
        assert_eq!(pause_calibrated_spins(1024), 512);
        assert_eq!(pause_calibrated_spins(1), 1);
    }
}
