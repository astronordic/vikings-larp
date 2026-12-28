//! Bounded cache-line lookahead for Scarlett's serial RT scene collector
//! (`LARP_RT_COLLECTOR_PREFETCH=1`, default off).
//!
//! Adapted from larp-more-better v0.6.3 (`apps/larp/src/title_opt/rt_collector.rs`),
//! GPL-3.0-or-later.

use super::verify_image_spans;

const SELECT_RVA: usize = 0x0326_26dd;
const INDEX_RVA: usize = 0x0326_26fb;
const SITE: usize = 0x0326_2703;
const INDEX_LOAD: [u8; 8] = [
    0x4c, 0x8d, 0x34, 0x52, // lea r14, [rdx + rdx*2]
    0x4a, 0x8b, 0x0c, 0xf7, // mov rcx, [rdi + r14*8]
];
const LOOKAHEAD: usize = 4;
const RECORD_BYTES: usize = 24;

// Fingerprint the count initialization, segment selection and loop back edge.
// These are also protected by the retail title hash at install.
const COUNTS: [u8; 16] = [
    0x8b, 0xae, 0xac, 0, 0, 0, // mov ebp, [rsi + 0xac]
    0x44, 0x8b, 0xbe, 0x9c, 0, 0, 0, // mov r15d, [rsi + 0x9c]
    0x41, 0x01, 0xef, // add r15d, ebp
];
const SELECT: [u8; 30] = [
    0x31, 0xc0, 0x41, 0x39, 0xed, 0x89, 0xe9, 0x44, 0x89, 0xea, 0x0f, 0x92, 0xc0, 0x41, 0x0f, 0x42,
    0xca, 0xc1, 0xe0, 0x04, 0x29, 0xca, 0x48, 0x8b, 0xbc, 0x06, 0xa0, 0, 0, 0,
];
const ADVANCE: [u8; 12] = [
    0x41, 0xff, 0xc5, // inc r13d
    0x45, 0x39, 0xfd, // cmp r13d, r15d
    0x0f, 0x85, 0xd6, 0xfd, 0xff, 0xff, // jne 0x32626dd
];
const ORIGINAL: [u8; 11] = [
    0x48, 0x89, 0x8c, 0x24, 0xa0, 0, 0, 0, // mov [rsp + 0xa0], rcx
    0x48, 0x85, 0xc9, // test rcx, rcx
];

// At SITE, RDI is the current segment's array, EDX its local index,
// EBP the first segment's count and R15D the combined count. EAX is 0
// for segment two or 16 for segment one.
//
// Keep the original record lookup at INDEX_RVA, including its fault site.
// Replay the stack store first. CALL reserves eight bytes for its return,
// so the original [RSP + 0xa0] destination is [RSP + 0xa8] in this stub.
// Use the actual local index EDX for the bounds check. RCX is restored
// from the just-written stack slot before the original TEST. The hint
// dereferences no record or entity pointer.
//
// The copied stub has only internal, relative branches.
core::arch::global_asm!(
    r"
    .text
    .globl larp_rt_collector_prefetch_begin
    .globl larp_rt_collector_prefetch_end
larp_rt_collector_prefetch_begin:
    mov [rsp + 0xa8], rcx
    mov ecx, r15d
    sub ecx, ebp
    test eax, eax
    cmovne ecx, ebp
    sub ecx, edx
    jbe 2f
    cmp ecx, {lookahead}
    jbe 2f
    prefetcht0 [rdi + r14*8 + {lookahead_bytes}]
2:
    mov rcx, [rsp + 0xa8]
    test rcx, rcx
    ret
larp_rt_collector_prefetch_end:
    ",
    lookahead = const LOOKAHEAD,
    lookahead_bytes = const LOOKAHEAD * RECORD_BYTES,
);

unsafe extern "C" {
    static larp_rt_collector_prefetch_begin: u8;
    static larp_rt_collector_prefetch_end: u8;
}

fn stub() -> &'static [u8] {
    let begin = &raw const larp_rt_collector_prefetch_begin;
    let end = &raw const larp_rt_collector_prefetch_end;
    // SAFETY: both symbols delimit the single immutable assembly routine above.
    unsafe { std::slice::from_raw_parts(begin, end.addr() - begin.addr()) }
}

pub(super) fn verify_loop(base: usize, info: &larp_pe::ImageInfo) -> Result<(), String> {
    let guards: [(usize, &[u8]); 5] = [
        (0x0326_25eb, &COUNTS),
        (SELECT_RVA, &SELECT),
        (INDEX_RVA, &INDEX_LOAD),
        (SITE, &ORIGINAL),
        (0x0326_28fb, &ADVANCE),
    ];
    for (rva, expected) in guards {
        if !info.sections.iter().any(|section| {
            section.characteristics & 0x2000_0000 != 0
                && rva >= section.rva as usize
                && rva + expected.len() <= section.rva as usize + section.virtual_size as usize
        }) {
            return Err(format!("guard at {rva:#x} outside executable image"));
        }
        // SAFETY: checked executable section of the matching mapped image.
        let actual =
            unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) };
        if actual != expected {
            return Err(format!("loop bytes changed at {rva:#x}"));
        }
    }

    let mut spans = [(SELECT_RVA as u64, (SITE + ORIGINAL.len()) as u64, None)];
    verify_image_spans(base, info, &mut spans)
}

pub(super) fn install(base: usize, info: &larp_pe::ImageInfo) {
    if let Err(e) = verify_loop(base, info) {
        tracing::warn!("RT collector prefetch skipped: {e}");
        return;
    }
    // SAFETY: the caller verified the retail title hash, and the displaced
    // instructions are checked again by call_stub before the title runs.
    match unsafe { larp_loader::call_stub(base + SITE, &ORIGINAL, stub()) } {
        Ok(()) => tracing::info!(
            lookahead = LOOKAHEAD,
            "RT collector prefetch installed (LARP_RT_COLLECTOR_PREFETCH=1)"
        ),
        Err(e) => tracing::warn!("RT collector prefetch skipped: {e}"),
    }
}

#[cfg(test)]
mod tests;
