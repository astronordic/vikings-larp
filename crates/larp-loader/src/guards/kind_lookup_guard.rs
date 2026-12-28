//! A kind lookup on the title screen that finds nothing goes on.
//!
//! The getter at `+0x56ed70` (build 1.0.2.1) gives the one-byte kind of a 16-bit id. It asks three tables in turn: the
//! first two answers are checked for null, the third is read unchecked (`mov al,[rax+0xe]`). When no table has the id
//! the title ends reading address `0xe`, on some PCs at every launch while it idles on the title screen.
//!
//! The caller that ended (`+0x258e252`) gives the kind to a table lookup that answers null for `0xff`, and on null
//! stores its own "none" and leaves. So for exactly that read the kind is `0xff`, the title's own "no kind", and the
//! getter goes on at its shared tail. Any other exception goes on to the crash report.
//!
//! `LARP_KIND_LOOKUP_GUARD=0` turns it off.
//!
//! Ported from Vodka Continued (38f85f85, by hombx), GPL-3.0-or-later.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_RECORD};

const TITLE_HASH: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
/// `mov al,[rax+0xe]` after the third lookup.
const FAULT_RVA: usize = 0x56edab;
/// The getter's shared tail: `movzx eax,al`.
const RESUME_RVA: usize = 0x56edae;
/// The field the read adds to the null answer.
const FIELD: usize = 0xe;
/// The kind the title's kind table answers null for.
const NO_KIND: u64 = 0xff;
/// Where [`SITE`] starts: the third lookup's arguments.
const SITE_RVA: usize = 0x56eda1;
/// `mov rcx,rdi; mov edx,esi; call +0x28cd220; mov al,[rax+0xe]; movzx eax,al; add rsp,0x28; pop rdi; pop rsi; ret`
const SITE: [u8; 23] = [
    0x48, 0x89, 0xf9, 0x89, 0xf2, 0xe8, 0x75, 0xe4, 0x35, 0x02, 0x8a, 0x40, 0x0e, 0x0f, 0xb6, 0xc0, 0x48, 0x83, 0xc4,
    0x28, 0x5f, 0x5e, 0xc3,
];

static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
static SEEN: AtomicU32 = AtomicU32::new(0);

/// Turns the guard on for a mapped image of the build it knows. Call before the title runs.
pub fn enable_kind_lookup_guard(hash: &str, base: usize) -> bool {
    let on = hash == TITLE_HASH && matches_image(base);
    TITLE_BASE.store(if on { base } else { 0 }, Relaxed);
    on
}

fn matches_image(base: usize) -> bool {
    base != 0 && base.checked_add(SITE_RVA).and_then(crate::crash::diagnostic_bytes) == Some(SITE)
}

pub(crate) fn recover(fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    let base = TITLE_BASE.load(Relaxed);
    if base == 0 || !recover_for(base, fault, ctx) {
        return false;
    }
    let n = SEEN.fetch_add(1, Relaxed).saturating_add(1);
    if n.is_power_of_two() {
        crate::crash::report_kind_lookup(n);
    }
    true
}

fn recover_for(base: usize, fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    if fault.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || fault.ExceptionFlags != 0
        || fault.NumberParameters != 2
        // A read of the field of a null answer, nothing else.
        || fault.ExceptionInformation[..2] != [0, FIELD]
        || ctx.Rax != 0
        || base.checked_add(FAULT_RVA) != Some(ctx.Rip as usize)
        || fault.ExceptionAddress as usize != ctx.Rip as usize
        || !matches_image(base)
    {
        return false;
    }
    // The tail widens al into the getter's result.
    ctx.Rax = NO_KIND;
    ctx.Rip = (base + RESUME_RVA) as u64;
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_read_of_no_kind_goes_on() {
        let image = SITE.to_vec();
        let base = image.as_ptr() as usize - SITE_RVA;
        assert!(!enable_kind_lookup_guard("other image", base));
        assert!(!enable_kind_lookup_guard(TITLE_HASH, 0));
        assert_eq!(image[FAULT_RVA - SITE_RVA..][..3], [0x8a, 0x40, FIELD as u8]);
        assert_eq!(image[RESUME_RVA - SITE_RVA..][..3], [0x0f, 0xb6, 0xc0]);

        let at = (base + FAULT_RVA) as u64;
        let seen = || {
            // SAFETY: the Windows structures contain integers, pointers and byte arrays.
            let (mut fault, mut ctx): (EXCEPTION_RECORD, CONTEXT) = unsafe { std::mem::zeroed() };
            fault.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
            fault.ExceptionAddress = at as *mut _;
            fault.NumberParameters = 2;
            fault.ExceptionInformation[1] = FIELD;
            ctx.Rip = at;
            (fault, ctx)
        };
        // A write, another address, an answer that is there, another place, another exception: not this fault.
        let others: [fn(&mut EXCEPTION_RECORD, &mut CONTEXT); 6] = [
            |fault, _| fault.ExceptionInformation[0] = 1,
            |fault, _| fault.ExceptionInformation[1] = FIELD + 1,
            |_, ctx| ctx.Rax = 0x1000,
            |_, ctx| ctx.Rip += 3,
            |fault, _| fault.ExceptionFlags = 1,
            |fault, _| fault.ExceptionCode += 1,
        ];
        for (i, change) in others.iter().enumerate() {
            let (mut fault, mut ctx) = seen();
            change(&mut fault, &mut ctx);
            let before = (ctx.Rax, ctx.Rip);
            assert!(!recover_for(base, &fault, &mut ctx), "{i}");
            assert_eq!((ctx.Rax, ctx.Rip), before, "{i}");
        }
        // Other code there (another build, a patch): not this fault.
        let mut changed = image.clone();
        changed[5] ^= 1;
        let changed_base = changed.as_ptr() as usize - SITE_RVA;
        let (mut fault, mut ctx) = seen();
        ctx.Rip = (changed_base + FAULT_RVA) as u64;
        fault.ExceptionAddress = ctx.Rip as *mut _;
        assert!(!recover_for(changed_base, &fault, &mut ctx));

        let (fault, mut ctx) = seen();
        assert!(!recover(&fault, &mut ctx), "off");
        assert!(enable_kind_lookup_guard(TITLE_HASH, base));
        assert!(recover(&fault, &mut ctx));
        assert_eq!((ctx.Rax, ctx.Rip), (NO_KIND, (base + RESUME_RVA) as u64));
        assert!(!enable_kind_lookup_guard(TITLE_HASH, 0));
    }
}
