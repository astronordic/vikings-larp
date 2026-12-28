#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Insn {
    pub len: usize,
    pub lock: bool,
    /// The REX byte in effect (0 without one).
    pub rex: u8,
    /// 0: one-byte map, 1: `0F`, 2: `0F 38`, 3: `0F 3A` (also the VEX/EVEX map).
    pub map: u8,
    pub vex: bool,
    pub opcode: u8,
    /// Offset of the ModRM byte, if the instruction has one.
    pub modrm_at: Option<usize>,
    /// Offset and size of the immediate (or relative displacement).
    pub imm_at: usize,
    pub imm_len: usize,
    /// Target of a direct near branch or call.
    pub target: Option<u64>,
}

impl Insn {
    pub fn modrm(&self, code: &[u8]) -> Option<u8> {
        self.modrm_at.map(|at| code[at])
    }

    /// The memory operand as `(base, index, scale, disp)` register
    /// numbers (`0..16`, `None` for none; base 16 means RIP).
    pub fn memory(&self, code: &[u8]) -> Option<(Option<u8>, Option<u8>, u8, i64)> {
        let at = self.modrm_at?;
        let modrm = code[at];
        let (md, rm) = (modrm >> 6, modrm & 7);
        if md == 3 {
            return None;
        }
        let rex_b = (self.rex & 1) << 3;
        let rex_x = (self.rex & 2) << 2;
        let mut p = at + 1;
        let (mut base, mut index, mut scale) = (Some(rm | rex_b), None, 1u8);
        if rm == 4 {
            let sib = code[p];
            p += 1;
            scale = 1 << (sib >> 6);
            let idx = ((sib >> 3) & 7) | rex_x;
            index = (idx != 4).then_some(idx);
            base = if sib & 7 == 5 && md == 0 { None } else { Some((sib & 7) | rex_b) };
        } else if rm == 5 && md == 0 {
            base = Some(16);
        }
        let disp = match md {
            1 => i64::from(code[p] as i8),
            2 => i64::from(i32::from_le_bytes(code[p..p + 4].try_into().ok()?)),
            _ if base.is_none() || base == Some(16) => i64::from(i32::from_le_bytes(code[p..p + 4].try_into().ok()?)),
            _ => 0,
        };
        Some((base, index, scale, disp))
    }

    /// The immediate, sign-extended.
    pub fn imm(&self, code: &[u8]) -> i64 {
        let b = &code[self.imm_at..self.imm_at + self.imm_len];
        match self.imm_len {
            1 => i64::from(b[0] as i8),
            2 => i64::from(i16::from_le_bytes([b[0], b[1]])),
            4 => i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            8 => i64::from_le_bytes(b.try_into().unwrap_or([0; 8])),
            _ => 0,
        }
    }
}

/// Size of the ModRM operand bytes (ModRM, SIB, displacement) at `at`.
fn modrm_len(code: &[u8], at: usize) -> Option<usize> {
    let modrm = *code.get(at)?;
    let (md, rm) = (modrm >> 6, modrm & 7);
    if md == 3 {
        return Some(1);
    }
    let mut n = 1;
    if rm == 4 {
        let sib = *code.get(at + 1)?;
        n += 1;
        if md == 0 && sib & 7 == 5 {
            n += 4;
        }
    } else if md == 0 && rm == 5 {
        n += 4;
    }
    n += match md {
        1 => 1,
        2 => 4,
        _ => 0,
    };
    Some(n)
}

/// One-byte map: (has ModRM, immediate kind). Immediate kinds:
/// 0 none, 1 imm8, 2 imm16/32 (by operand size), 3 imm16, 4 rel8,
/// 5 rel32, 6 moffs, 7 imm16+imm8, 8 imm16/32/64 (`mov r, imm`),
/// 9 group-dependent (F6/F7: imm only for /0 and /1), 255 invalid.
fn one_byte(op: u8) -> (bool, u8) {
    match op {
        0x00..=0x3f => match op & 7 {
            0..=3 => (true, 0),
            4 => (false, 1),
            5 => (false, 2),
            // 06/07/0E/16/17/1E/1F/27/2F/37/3F: invalid in 64-bit mode
            // (the prefixes and 0F never get here).
            _ => (false, 255),
        },
        0x50..=0x5f => (false, 0),
        0x60..=0x62 => (false, 255),
        0x63 => (true, 0),
        0x68 => (false, 2),
        0x69 => (true, 2),
        0x6a => (false, 1),
        0x6b => (true, 1),
        0x6c..=0x6f => (false, 0),
        0x70..=0x7f => (false, 4),
        0x80 | 0x83 => (true, 1),
        0x81 => (true, 2),
        0x82 => (false, 255),
        0x84..=0x8f => (true, 0),
        0x90..=0x99 | 0x9b..=0x9f => (false, 0),
        0x9a => (false, 255),
        0xa0..=0xa3 => (false, 6),
        0xa4..=0xa7 | 0xaa..=0xaf => (false, 0),
        0xa8 => (false, 1),
        0xa9 => (false, 2),
        0xb0..=0xb7 => (false, 1),
        0xb8..=0xbf => (false, 8),
        0xc0 | 0xc1 => (true, 1),
        0xc2 => (false, 3),
        0xc3 => (false, 0),
        0xc6 => (true, 1),
        0xc7 => (true, 2),
        0xc8 => (false, 7),
        0xc9 | 0xcb | 0xcc | 0xcf => (false, 0),
        0xca => (false, 3),
        0xcd => (false, 1),
        0xd0..=0xd3 => (true, 0),
        0xd7 => (false, 0),
        0xd8..=0xdf => (true, 0),
        0xe0..=0xe3 => (false, 4),
        0xe4..=0xe7 => (false, 1),
        0xe8 | 0xe9 => (false, 5),
        0xeb => (false, 4),
        0xec..=0xef => (false, 0),
        0xf1 | 0xf4 | 0xf5 | 0xf8..=0xfd => (false, 0),
        0xf6 | 0xf7 => (true, 9),
        0xfe | 0xff => (true, 0),
        _ => (false, 255),
    }
}

/// `0F` map: (has ModRM, immediate kind) as [`one_byte`].
fn two_byte(op: u8) -> (bool, u8) {
    match op {
        0x00..=0x03 | 0x0d | 0x10..=0x1f | 0x20..=0x23 | 0x28..=0x2f => (true, 0),
        0x05..=0x09 | 0x0b | 0x0e | 0x30..=0x35 | 0x37 | 0x77 => (false, 0),
        0x0f => (true, 1),
        0x40..=0x6f | 0x74..=0x76 | 0x78..=0x79 | 0x7c..=0x7f => (true, 0),
        0x70..=0x73 => (true, 1),
        0x80..=0x8f => (false, 5),
        0x90..=0x9f => (true, 0),
        0xa0..=0xa2 | 0xa8..=0xaa => (false, 0),
        0xa3 | 0xa5 | 0xab | 0xad..=0xaf => (true, 0),
        0xa4 | 0xac | 0xba => (true, 1),
        0xb0..=0xb9 | 0xbb..=0xbf => (true, 0),
        0xc0 | 0xc1 | 0xc3 | 0xc7 => (true, 0),
        0xc2 | 0xc4..=0xc6 => (true, 1),
        0xc8..=0xcf => (false, 0),
        0xd0..=0xff => (true, 0),
        _ => (false, 255),
    }
}

fn is_legacy_prefix(b: u8) -> bool {
    matches!(b, 0xf0 | 0xf2 | 0xf3 | 0x2e | 0x36 | 0x3e | 0x26 | 0x64 | 0x65 | 0x66 | 0x67)
}

/// Decodes the instruction at the start of `code`, which lies at `ip`.
pub fn decode(code: &[u8], ip: u64) -> Option<Insn> {
    let code = &code[..code.len().min(15)];
    let mut p = 0usize;
    let (mut lock, mut opsize, mut addr32, mut rep) = (false, false, false, 0u8);
    let mut rex = 0u8;
    loop {
        let b = *code.get(p)?;
        if is_legacy_prefix(b) {
            match b {
                0xf0 => lock = true,
                0x66 => opsize = true,
                0x67 => addr32 = true,
                0xf2 | 0xf3 => rep = b,
                _ => {}
            }
            // A REX before a legacy prefix is ignored.
            rex = 0;
            p += 1;
        } else if b & 0xf0 == 0x40 {
            rex = b;
            p += 1;
        } else {
            break;
        }
    }
    let rex_w = rex & 8 != 0;
    let op0 = *code.get(p)?;
    p += 1;
    let mut insn = Insn {
        len: 0,
        lock,
        rex,
        map: 0,
        vex: false,
        opcode: op0,
        modrm_at: None,
        imm_at: 0,
        imm_len: 0,
        target: None,
    };

    // VEX (C4/C5), EVEX (62) and XOP (8F with map >= 8).
    let xop = op0 == 0x8f && code.get(p).is_some_and(|&b| b & 0x1f >= 8);
    if matches!(op0, 0xc4 | 0xc5 | 0x62) || xop {
        if lock || opsize || rep != 0 || rex != 0 {
            return None;
        }
        let map = match op0 {
            0xc5 => {
                p += 1;
                1u8
            }
            0x62 => {
                let p0 = *code.get(p)?;
                let p1 = *code.get(p + 1)?;
                if p1 & 4 == 0 {
                    return None;
                }
                p += 3;
                let map = p0 & 7;
                // Maps 5/6 (AVX512-FP16) are not decoded: no console CPU has them.
                if !matches!(map, 1..=3) || p0 & 8 != 0 {
                    return None;
                }
                map
            }
            0xc4 => {
                let map = *code.get(p)? & 0x1f;
                if !(1..=3).contains(&map) {
                    return None;
                }
                p += 2;
                map
            }
            _ => {
                let map = *code.get(p)? & 0x1f;
                if !(8..=10).contains(&map) {
                    return None;
                }
                p += 2;
                map
            }
        };
        let op = *code.get(p)?;
        p += 1;
        insn.vex = true;
        insn.map = map;
        insn.opcode = op;
        let has_modrm = !(map == 1 && op == 0x77);
        if has_modrm {
            insn.modrm_at = Some(p);
            p += modrm_len(code, p)?;
        }
        let imm = match map {
            1 if matches!(op, 0x70..=0x73 | 0xc2 | 0xc4..=0xc6) => 1,
            3 | 8 => 1,
            10 => 4,
            _ => 0,
        };
        insn.imm_at = p;
        insn.imm_len = imm;
        p += imm;
        if p > code.len() {
            return None;
        }
        insn.len = p;
        return Some(insn);
    }

    let (has_modrm, kind) = if op0 == 0x0f {
        let op1 = *code.get(p)?;
        p += 1;
        match op1 {
            0x38 => {
                insn.map = 2;
                insn.opcode = *code.get(p)?;
                p += 1;
                (true, 0)
            }
            0x3a => {
                insn.map = 3;
                insn.opcode = *code.get(p)?;
                p += 1;
                (true, 1)
            }
            _ => {
                insn.map = 1;
                insn.opcode = op1;
                let (m, mut k) = two_byte(op1);
                // SSE4a `extrq`/`insertq` with immediates.
                if op1 == 0x78 && (opsize || rep == 0xf2) {
                    k = 10;
                }
                (m, k)
            }
        }
    } else {
        one_byte(op0)
    };
    if kind == 255 {
        return None;
    }
    if has_modrm {
        insn.modrm_at = Some(p);
        // `mov Sreg` names only six segment registers.
        if insn.map == 0 && matches!(op0, 0x8c | 0x8e) && (*code.get(p)? >> 3) & 7 > 5 {
            return None;
        }
        p += modrm_len(code, p)?;
    }
    let imm = match kind {
        0 => 0,
        1 | 4 => 1,
        2 => {
            if opsize && !rex_w { 2 } else { 4 }
        }
        3 => 2,
        5 => 4,
        6 => {
            if addr32 { 4 } else { 8 }
        }
        7 => 3,
        8 => {
            if rex_w {
                8
            } else if opsize {
                2
            } else {
                4
            }
        }
        9 => {
            let reg = (code.get(insn.modrm_at?)? >> 3) & 7;
            match (reg, op0) {
                (0 | 1, 0xf6) => 1,
                (0 | 1, _) => {
                    if opsize && !rex_w { 2 } else { 4 }
                }
                _ => 0,
            }
        }
        10 => 2,
        _ => return None,
    };
    insn.imm_at = p;
    insn.imm_len = imm;
    p += imm;
    if p > code.len() {
        return None;
    }
    insn.len = p;
    if kind == 4 || kind == 5 {
        insn.target = Some(ip.wrapping_add(p as u64).wrapping_add(insn.imm(code) as u64));
    }
    Some(insn)
}
