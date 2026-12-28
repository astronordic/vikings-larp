// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
// In this port `configure` runs from `patch_clzero_loops`
// (image load, before title code) rather than from crash.rs.
//
//! `insertq` done natively: where it first faults, the instruction becomes a
//! call to a thunk of SSE2 code that does its work, so it no longer raises
//! an exception at every execution.
//!
//! The title runs `insertq` (SSE4a, the console's processor has it) in code
//! that runs every frame: on a host without SSE4a each execution was an
//! illegal-instruction exception, thousands a second, each microseconds
//! long. The immediate form is 6 or 7 bytes, so a 5-byte `call rel32` and a
//! NOP fit in its own bytes: no other instruction changes, and nothing can
//! jump into the middle of the replacement that could not before.
//!
//! A site is patched where it faults, never found by scanning: the fault's
//! address is an instruction the processor ran, where a scan would have to
//! trust bytes or unwind data to find instruction starts (the title's
//! `.pdata` does not cover all of its `insertq`s). The bytes change in one
//! compare-exchange of the aligned 8 or 16 bytes holding them, so another
//! thread running the code sees the old instruction or the call, never a
//! mix; a thread that faulted on the old one and then reads the call resumes
//! at the same address ([`resumes`]). A site whose bytes no compare-exchange
//! covers, or anything else that fails, stays emulated, as before.
//!
//! Each thunk is a function with unwind data ([`Layout`]), so a stack walk
//! (an exception, a profiler, a crash report) inside one finds the title's
//! frame. `LARP_PATCH_INSERTQ=0` emulates every execution instead.

/// The switch that turns the patch off.
const SWITCH: &str = "LARP_PATCH_INSERTQ";

/// Bytes of a thunk page one thunk, its constant and its unwind data take.
const SLOT: usize = 128;

/// Sites remembered (patched or refused); past this, sites stay emulated.
const SITES: usize = 64;

/// The prolog: `lea rsp, [rsp - 16]`, which moves the stack pointer
/// without touching the flags.
const PROLOG: [u8; 5] = [0x48, 0x8D, 0x64, 0x24, 0xF0];
/// `lea rsp, [rsp + 16]`.
const EPILOG: [u8; 5] = [0x48, 0x8D, 0x64, 0x24, 0x10];

/// Where a thunk's parts sit in its slot, from the slot's start (aligned to
/// 16, as the constant must be for `pand`). The slot ends with room for its
/// two RUNTIME_FUNCTION entries, written when it is placed.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Layout {
    /// The slot's bytes: code, constant, unwind data.
    bytes: Vec<u8>,
    /// The `ret`, the last byte of code: the first function ends there, a
    /// second (no unwind codes: the return address is at the stack pointer
    /// again) covers it.
    ret: usize,
    /// The unwind data of the code before `ret` (16 bytes allocated by its
    /// 5-byte prolog), and of the `ret`.
    unwind: usize,
    unwind_ret: usize,
    /// The two 12-byte RUNTIME_FUNCTION entries.
    functions: usize,
}

/// The slot of the thunk for `insertq xmm<dst>, xmm<src>, len, index`:
/// called in place of it, it leaves `dst` as [`super::insertq`] and the
/// emulator do (the field replaced, the high quadword zeroed) and every
/// other register and the flags as they were. Its scratch XMM register is
/// kept in the 16 bytes its prolog takes off the stack. None for a field
/// that runs past bit 63 (the emulator drops its high bits; such sites stay
/// emulated).
fn layout(dst: usize, src: usize, len: u8, index: u8) -> Option<Layout> {
    let len = match len & 63 {
        0 => 64u32,
        n => u32::from(n),
    };
    let index = u32::from(index & 63);
    if dst > 15 || src > 15 || len + index > 64 {
        return None;
    }
    let scratch = (0..16u8).find(|&r| usize::from(r) != dst && usize::from(r) != src)?;
    let (d, s, from) = (dst as u8, scratch, src as u8);
    // `prefix [REX] 0F op ModRM`, with `reg` in ModRM.reg and `rm` in ModRM.rm.
    let sse = |code: &mut Vec<u8>, prefix: u8, op: u8, reg: u8, rm: u8, mode: u8| {
        code.push(prefix);
        let rex = 0x40 | (reg >> 3) << 2 | rm >> 3;
        if rex != 0x40 {
            code.push(rex);
        }
        code.extend_from_slice(&[0x0F, op, mode | (reg & 7) << 3 | (rm & 7)]);
    };
    let mut code = Vec::with_capacity(SLOT);
    code.extend_from_slice(&PROLOG);
    // movdqu [rsp], xmm<s>
    sse(&mut code, 0xF3, 0x7F, s, 4, 0x00);
    code.push(0x24);
    // xmm<s> = src's low `len` bits at `index`, nothing else:
    // movdqa xmm<s>, xmm<src>; psllq xmm<s>, 64 - len; psrlq xmm<s>, 64 - len - index; movq xmm<s>, xmm<s>
    sse(&mut code, 0x66, 0x6F, s, from, 0xC0);
    sse(&mut code, 0x66, 0x73, 6, s, 0xC0);
    code.push((64 - len) as u8);
    sse(&mut code, 0x66, 0x73, 2, s, 0xC0);
    code.push((64 - len - index) as u8);
    sse(&mut code, 0xF3, 0x7E, s, s, 0xC0);
    // pand xmm<dst>, [rip + keep]; por xmm<dst>, xmm<s>
    sse(&mut code, 0x66, 0xDB, d, 5, 0x00);
    let keep_disp = code.len();
    code.extend_from_slice(&[0; 4]);
    sse(&mut code, 0x66, 0xEB, d, s, 0xC0);
    // movdqu xmm<s>, [rsp]
    sse(&mut code, 0xF3, 0x6F, s, 4, 0x00);
    code.push(0x24);
    code.extend_from_slice(&EPILOG);
    let ret = code.len();
    code.push(0xC3);
    // keep: the bits of dst outside the field; its high quadword is cleared.
    code.resize(code.len().next_multiple_of(16), 0xCC);
    let keep = code.len();
    let field = if len == 64 {
        u64::MAX
    } else {
        ((1u64 << len) - 1) << index
    };
    code.extend_from_slice(&(!field).to_le_bytes());
    code.extend_from_slice(&0u64.to_le_bytes());
    let disp = (keep - (keep_disp + 4)) as i32;
    code[keep_disp..keep_disp + 4].copy_from_slice(&disp.to_le_bytes());
    // UNWIND_INFO, version 1: the prolog allocates 16 bytes (UWOP_ALLOC_SMALL,
    // (16 - 8) / 8 = 1, at the prolog's end); the codes are padded to an even count.
    let unwind = code.len();
    code.extend_from_slice(&[
        0x01,
        PROLOG.len() as u8,
        1,
        0,
        PROLOG.len() as u8,
        0x12,
        0,
        0,
    ]);
    // The ret's: nothing to undo.
    let unwind_ret = code.len();
    code.extend_from_slice(&[0x01, 0, 0, 0]);
    let functions = code.len();
    (functions + 2 * 12 <= SLOT).then_some(Layout {
        bytes: code,
        ret,
        unwind,
        unwind_ret,
        functions,
    })
}

/// The bytes a site of `n` bytes becomes: `call rel32` to the thunk, then a
/// NOP over the rest, where the thunk returns.
fn site_bytes(rel: i32, n: usize) -> Option<[u8; 8]> {
    let mut new = [0u8; 8];
    new[0] = 0xE8;
    new[1..5].copy_from_slice(&rel.to_le_bytes());
    match n {
        6 => new[5] = 0x90,
        7 => new[5..7].copy_from_slice(&[0x66, 0x90]),
        _ => return None,
    }
    Some(new)
}

/// The naturally aligned 8 or 16 bytes holding `n` bytes at `at`: `(start,
/// width)`. None when they cross a 16-byte boundary.
fn span(at: u64, n: usize) -> Option<(u64, usize)> {
    [8usize, 16].into_iter().find_map(|width| {
        let start = at & !(width as u64 - 1);
        (at + n as u64 <= start + width as u64).then_some((start, width))
    })
}

pub(super) use host::{configure, patch, resumes};

mod host;

#[cfg(test)]
mod tests;
