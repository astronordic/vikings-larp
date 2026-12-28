use super::*;
use super::super::win32::{
    FlushInstructionCache, GetCurrentProcess, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
    PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
};
use super::super::x86;
use std::ffi::c_void;

/// `(offset, instruction)` of every instruction of `code`.
fn decode_all(code: &[u8]) -> Vec<(usize, x86::Insn)> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < code.len() {
        let ins = x86::decode(&code[pos..], pos as u64).expect("valid instruction");
        out.push((pos, ins));
        pos += ins.len;
    }
    out
}

/// `prefetcht0 m8` (`0F 18 /1`).
fn is_prefetcht0(code: &[u8], (at, ins): &(usize, x86::Insn)) -> bool {
    ins.map == 1 && ins.opcode == 0x18 && (ins.modrm(&code[*at..]).unwrap() >> 3) & 7 == 1
}

#[repr(C)]
struct Inputs {
    records: *const [u64; 3],
    index: u32,
    global: u32,
    first: u32,
    total: u32,
    selector: u32,
    vector: [u8; 32],
    poison: u64,
}

#[derive(Default, Debug, PartialEq, Eq)]
#[repr(C)]
struct Outputs {
    entity: u64,
    scaled_index: u64,
    stored: u64,
    left: u64,
    right: u64,
    flags: u64,
    selector: u32,
    local_index: u32,
    hint: usize,
    vector0: [u8; 32],
    vector6: [u8; 32],
}

core::arch::global_asm!(
    r"
        .text
        .globl larp_rt_collector_run_excerpt
        .seh_proc larp_rt_collector_run_excerpt
larp_rt_collector_run_excerpt:
        push rbp
        .seh_pushreg rbp
        push rdi
        .seh_pushreg rdi
        push r13
        .seh_pushreg r13
        push r14
        .seh_pushreg r14
        push r15
        .seh_pushreg r15
        sub rsp, 0xc0
        .seh_stackalloc 0xc0
        vmovaps [rsp + 0xb0], xmm6
        .seh_savexmm xmm6, 0xb0
        .seh_endprologue
        mov r10, rcx
        mov r11, r8
        mov rdi, [rdx + {records}]
        mov r13d, [rdx + {global}]
        mov ebp, [rdx + {first}]
        mov r15d, [rdx + {total}]
        mov eax, [rdx + {selector}]
        vmovups ymm0, [rdx + {vector}]
        vpxor ymm6, ymm0, ymm0
        vpcmpeqd ymm6, ymm6, ymm6
        vpxor ymm6, ymm6, ymm0
        mov r8, [rdx + {poison}]
        mov [rsp + 0x90], r8
        mov [rsp + 0x98], r8
        mov [rsp + 0xa0], r8
        mov edx, [rdx + {index}]
        mov r8d, 0
        call r10
        pushfq
        pop r10
        mov [r11 + {entity}], rcx
        mov [r11 + {scaled}], r14
        mov rcx, [rsp + 0x98]
        mov [r11 + {stored}], rcx
        mov rcx, [rsp + 0x90]
        mov [r11 + {left}], rcx
        mov rcx, [rsp + 0xa0]
        mov [r11 + {right}], rcx
        mov [r11 + {flags}], r10
        mov [r11 + {selector_out}], eax
        mov [r11 + {index_out}], edx
        mov [r11 + {hint}], r8
        vmovups [r11 + {vector0}], ymm0
        vmovups [r11 + {vector6}], ymm6
        vmovaps xmm6, [rsp + 0xb0]
        vzeroupper
        add rsp, 0xc0
        pop r15
        pop r14
        pop r13
        pop rdi
        pop rbp
        ret
        .seh_endproc
        ",
    records = const std::mem::offset_of!(Inputs, records),
    index = const std::mem::offset_of!(Inputs, index),
    global = const std::mem::offset_of!(Inputs, global),
    first = const std::mem::offset_of!(Inputs, first),
    total = const std::mem::offset_of!(Inputs, total),
    selector = const std::mem::offset_of!(Inputs, selector),
    vector = const std::mem::offset_of!(Inputs, vector),
    poison = const std::mem::offset_of!(Inputs, poison),
    entity = const std::mem::offset_of!(Outputs, entity),
    scaled = const std::mem::offset_of!(Outputs, scaled_index),
    stored = const std::mem::offset_of!(Outputs, stored),
    left = const std::mem::offset_of!(Outputs, left),
    right = const std::mem::offset_of!(Outputs, right),
    flags = const std::mem::offset_of!(Outputs, flags),
    selector_out = const std::mem::offset_of!(Outputs, selector),
    index_out = const std::mem::offset_of!(Outputs, local_index),
    hint = const std::mem::offset_of!(Outputs, hint),
    vector0 = const std::mem::offset_of!(Outputs, vector0),
    vector6 = const std::mem::offset_of!(Outputs, vector6),
);

unsafe extern "system" {
    fn larp_rt_collector_run_excerpt(
        entry: *const c_void,
        input: &Inputs,
        output: &mut Outputs,
    );
}

struct Excerpt(*mut c_void);

impl Excerpt {
    fn new(replacement: Option<&[u8]>) -> Self {
        let code: Vec<u8> = INDEX_LOAD
            .into_iter()
            .chain(ORIGINAL)
            .chain([0xc3])
            .collect();
        // SAFETY: private allocation for the short, complete excerpt.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            assert!(!page.is_null());
            let excerpt = Self(page);
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast(), code.len());
            let mut previous = 0;
            assert_ne!(
                VirtualProtect(page, 4096, PAGE_EXECUTE_READ, &mut previous),
                0
            );
            assert_ne!(
                FlushInstructionCache(GetCurrentProcess(), page, code.len()),
                0
            );
            if let Some(replacement) = replacement {
                larp_loader::call_stub(
                    page as usize + INDEX_LOAD.len(),
                    &ORIGINAL,
                    replacement,
                )
                .unwrap();
            }
            excerpt
        }
    }

    fn run(&self, input: &Inputs) -> Outputs {
        let mut output = Outputs::default();
        // SAFETY: running the copied excerpt on the AVX2-capable test
        // thread with valid records and a Win64 scratch frame.
        unsafe { larp_rt_collector_run_excerpt(self.0, input, &mut output) };
        output.flags &= 0x8c5; // defined TEST flags: OF, SF, ZF, PF, CF
        output
    }
}

impl Drop for Excerpt {
    fn drop(&mut self) {
        // SAFETY: this allocation is exclusive and no call is in flight.
        unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
    }
}

#[test]
fn rt_collector_prefetch_preserves_win64_record_walk() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let originals = Excerpt::new(None);
    let candidate = Excerpt::new(Some(stub()));
    let mut rng = 0x4c41_5250_5343_454eu64;
    for first in 0..=24 {
        for second in 0..=24 {
            let total = first + second;
            let records: Vec<[u64; 3]> = (0..total)
                .map(|i| {
                    rng = rng.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
                    let entity = if rng & 15 == 0 { 0 } else { rng };
                    [entity, rng.rotate_left(17), u64::from(i)]
                })
                .collect();
            let mut old_order = Vec::new();
            let mut new_order = Vec::new();
            for i in 0..total {
                let in_first = i < first;
                let (records_ptr, index) = if in_first {
                    (records.as_ptr(), i)
                } else {
                    (records[first as usize..].as_ptr(), i - first)
                };
                let input = Inputs {
                    records: records_ptr,
                    index,
                    global: i,
                    first,
                    total,
                    selector: u32::from(in_first) << 4,
                    vector: std::array::from_fn(|lane| {
                        (rng.rotate_left(lane as u32) >> 56) as u8
                    }),
                    poison: !records[i as usize][0],
                };
                let old = originals.run(&input);
                let new = candidate.run(&input);
                assert_eq!(old, new, "first={first}, second={second}, index={i}");
                assert_eq!(new.entity, records[i as usize][0]);
                assert_eq!(new.stored, new.entity);
                assert_eq!((new.left, new.right), (input.poison, input.poison));
                assert_eq!(new.scaled_index, 3 * u64::from(index));
                assert_eq!(new.vector0, input.vector);
                assert_eq!(new.vector6, input.vector.map(|value| !value));
                assert_eq!(new.flags & 0x40 != 0, new.entity == 0);
                // The real collector exits on a null record. Keep that
                // sentinel and order when recording the differential trace.
                old_order.push((i, old.stored));
                new_order.push((i, new.stored));
                if old.entity == 0 {
                    break;
                }
            }
            assert_eq!(old_order, new_order);
        }
    }
}

#[test]
fn rt_collector_prefetch_executes_only_an_in_bounds_hint() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    // Make the cache hint observable in a test copy of the assembled
    // stub. LEA uses the same effective address, with a trailing NOP
    // to leave both branch displacements exactly as assembled.
    let mut instrumented = stub().to_vec();
    let (at, hint) = decode_all(&instrumented)
        .into_iter()
        .find(|i| is_prefetcht0(&instrumented, i))
        .unwrap();
    assert_eq!(hint.len, 6, "REX + prefetcht0 [rdi + r14*8 + disp8]");
    instrumented[at..at + 6].copy_from_slice(&[
        0x4e,
        0x8d,
        0x44,
        0xf7,
        (LOOKAHEAD * RECORD_BYTES) as u8,
        0x90,
    ]);
    let observe = Excerpt::new(Some(&instrumented));
    let records = [[1u64, 2, 3]; 24];
    for first_count in 0..=24 {
        for second_count in 0..=24 {
            for first_segment in [false, true] {
                let len = if first_segment {
                    first_count
                } else {
                    second_count
                };
                for index in 0..24 {
                    let result = observe.run(&Inputs {
                        records: records.as_ptr(),
                        index,
                        global: if first_segment {
                            index
                        } else {
                            first_count + index
                        },
                        first: first_count,
                        total: first_count + second_count,
                        selector: u32::from(first_segment) << 4,
                        vector: [0; 32],
                        poison: !1u64,
                    });
                    let ahead = index as usize + LOOKAHEAD;
                    let expected = records
                        .get(ahead)
                        .filter(|_| ahead < len as usize)
                        .map_or(0, |record| std::ptr::from_ref(record).addr());
                    assert_eq!(
                        result.hint, expected,
                        "first={first_segment}, len={len}, index={index}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires the original image via LARP_RT_COLLECTOR_TEST_IMAGE"]
fn rt_collector_prefetch_checks_the_original_image() {
    let path = std::env::var_os("LARP_RT_COLLECTOR_TEST_IMAGE").expect("original image path");
    let raw = std::fs::read(path).expect("read original image");
    assert_eq!(
        blake3::hash(&raw).to_hex().as_str(),
        super::super::TITLE_IMAGE_BLAKE3
    );
    let info = larp_pe::ImageInfo::parse(&raw).expect("parse original image");
    let mut mapped = vec![0; info.size_of_image as usize];
    for section in &info.sections {
        let start = section.rva as usize;
        let from = section.file_offset as usize;
        let len = (section.file_size as usize).min(section.virtual_size as usize);
        mapped[start..start + len].copy_from_slice(&raw[from..from + len]);
    }
    verify_loop(mapped.as_ptr() as usize, &info).expect("original loop proof");

    // A mismatched site, even with the original section layout, must refuse.
    mapped[SELECT_RVA] ^= 0xff;
    assert!(verify_loop(mapped.as_ptr() as usize, &info).is_err());
}

#[test]
fn rt_collector_prefetch_hint_stays_in_the_selected_segment() {
    const RSP: u8 = 4;
    const RCX: u8 = 1;
    const RDI: u8 = 7;
    const R14: u8 = 14;
    let code = stub();
    let instructions = decode_all(code);
    let reg = |(at, ins): &(usize, x86::Insn)| {
        ((ins.modrm(&code[*at..]).unwrap() >> 3) & 7) | ((ins.rex & 4) << 1)
    };
    let mem = |(at, ins): &(usize, x86::Insn)| ins.memory(&code[*at..]);

    // `mov [rsp + 0xa8], rcx`
    let store = instructions.first().unwrap();
    assert_eq!((store.1.map, store.1.opcode, store.1.rex & 8), (0, 0x89, 8));
    assert_eq!(mem(store), Some((Some(RSP), None, 1, 0xa8)));
    assert_eq!(reg(store), RCX);
    let (last_at, last) = instructions.last().unwrap();
    assert_eq!((last.map, last.opcode), (0, 0xc3), "ret");
    assert_eq!(last_at + last.len, code.len());

    let hint = instructions
        .iter()
        .find(|i| is_prefetcht0(code, i))
        .unwrap();
    assert_eq!(
        mem(hint),
        Some((Some(RDI), Some(R14), 8, (LOOKAHEAD * RECORD_BYTES) as i64))
    );
    // `mov rcx, [rsp + 0xa8]` right after the hint.
    let restore_at = hint.0 + hint.1.len;
    let restore = instructions.iter().find(|i| i.0 == restore_at).unwrap();
    assert_eq!((restore.1.map, restore.1.opcode, restore.1.rex & 8), (0, 0x8b, 8));
    assert_eq!(mem(restore), Some((Some(RSP), None, 1, 0xa8)));
    assert_eq!(reg(restore), RCX);
    // Both bounds checks (`jbe`) skip exactly the hint.
    let guards: Vec<_> = instructions
        .iter()
        .filter(|(_, i)| (i.map == 0 && i.opcode == 0x76) || (i.map == 1 && i.opcode == 0x86))
        .collect();
    assert_eq!(guards.len(), 2);
    assert!(
        guards
            .iter()
            .all(|(_, i)| i.target == Some(restore_at as u64))
    );
    // No other branch in the copied stub.
    assert_eq!(instructions.iter().filter(|(_, i)| i.target.is_some()).count(), 2);
}
