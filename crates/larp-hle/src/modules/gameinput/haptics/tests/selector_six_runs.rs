use super::super::selector_six;
use std::sync::atomic::{AtomicU32, Ordering};

#[repr(C)]
#[derive(Default)]
#[allow(dead_code)]
struct Probe {
    stub: u64,
    sends: u64,
    gain: f32,
    pad0: u32,
    regs_in: [u64; 5],
    xmm_in: [u64; 2],
    regs_out: [u64; 5],
    xmm_out: [u64; 2],
    rsp_out: u64,
    rdi_out: u64,
    xmm6_out: u32,
    pad1: u32,
    send_group: u32,
    send_gain: f32,
    send_channel: u64,
    send_sends: u64,
    send_rsp: u64,
    send_calls: u64,
    rsp_in: u64,
}

const _: () = {
    assert!(std::mem::offset_of!(Probe, regs_in) == 0x18);
    assert!(std::mem::offset_of!(Probe, xmm_in) == 0x40);
    assert!(std::mem::offset_of!(Probe, regs_out) == 0x50);
    assert!(std::mem::offset_of!(Probe, xmm_out) == 0x78);
    assert!(std::mem::offset_of!(Probe, rsp_out) == 0x88);
    assert!(std::mem::offset_of!(Probe, xmm6_out) == 0x98);
    assert!(std::mem::offset_of!(Probe, send_group) == 0xa0);
    assert!(std::mem::offset_of!(Probe, send_calls) == 0xc0);
    assert!(std::mem::offset_of!(Probe, rsp_in) == 0xc8);
};

#[unsafe(naked)]
unsafe extern "C" fn enter(_probe: *mut Probe) {
    core::arch::naked_asm!(
        "push rbx",
        "push rbp",
        "push rdi",
        "push rsi",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "sub rsp, 0x18",
        "vmovups xmmword ptr [rsp], xmm6",
        "mov r12, rcx",
        "mov rdi, qword ptr [r12 + 0x08]",
        "vmovd xmm6, dword ptr [r12 + 0x10]",
        "vmovq xmm0, qword ptr [r12 + 0x40]",
        "vmovq xmm1, qword ptr [r12 + 0x48]",
        "mov rax, qword ptr [r12 + 0x18]",
        "mov rcx, qword ptr [r12 + 0x20]",
        "mov rdx, qword ptr [r12 + 0x28]",
        "mov r8, qword ptr [r12 + 0x30]",
        "mov r9, qword ptr [r12 + 0x38]",
        "mov qword ptr [r12 + 0xc8], rsp",
        "jmp qword ptr [r12]",
    )
}

#[unsafe(naked)]
unsafe extern "C" fn fake_send() {
    core::arch::naked_asm!(
        "mov dword ptr [r12 + 0xa0], ecx",
        "vmovd dword ptr [r12 + 0xa4], xmm1",
        "mov qword ptr [r12 + 0xa8], r9",
        "mov qword ptr [r12 + 0xb0], r8",
        "mov qword ptr [r12 + 0xb8], rsp",
        "inc qword ptr [r12 + 0xc0]",
        "mov qword ptr [rsp + 0x08], -1",
        "mov qword ptr [rsp + 0x10], -1",
        "mov qword ptr [rsp + 0x18], -1",
        "mov qword ptr [rsp + 0x20], -1",
        "mov rax, -1",
        "mov rcx, -1",
        "mov rdx, -1",
        "mov r8, -1",
        "mov r9, -1",
        "vpcmpeqd xmm0, xmm0, xmm0",
        "vpcmpeqd xmm1, xmm1, xmm1",
        "ret",
    )
}

#[unsafe(naked)]
unsafe extern "C" fn fake_case() {
    core::arch::naked_asm!(
        "mov qword ptr [r12 + 0x50], rax",
        "mov qword ptr [r12 + 0x58], rcx",
        "mov qword ptr [r12 + 0x60], rdx",
        "mov qword ptr [r12 + 0x68], r8",
        "mov qword ptr [r12 + 0x70], r9",
        "vmovq qword ptr [r12 + 0x78], xmm0",
        "vmovq qword ptr [r12 + 0x80], xmm1",
        "mov qword ptr [r12 + 0x88], rsp",
        "mov qword ptr [r12 + 0x90], rdi",
        "vmovd dword ptr [r12 + 0x98], xmm6",
        "vmovups xmm6, xmmword ptr [rsp]",
        "add rsp, 0x18",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rsi",
        "pop rdi",
        "pop rbp",
        "pop rbx",
        "ret",
    )
}

fn run(stub: usize, gain: f32) -> Probe {
    let mut probe = Probe {
        stub: stub as u64,
        sends: 0x5e4d_5e4d_0000_0010,
        gain,
        regs_in: [
            0x1111_0000_0000_00aa,
            0x2222_0000_0000_00cc,
            0x3333_0000_0000_00dd,
            0x4444_0000_0000_0088,
            0x5555_0000_0000_0099,
        ],
        xmm_in: [0x3f80_0000_4000_0000, 0x4040_0000_4080_0000],
        ..Probe::default()
    };
    unsafe { enter(&mut probe) };
    probe
}

#[test]
fn selector_six_sends_twice_the_gain_on_channel_zero_and_resumes_the_case() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        VirtualFree,
    };
    let route = AtomicU32::new(u32::MAX);
    let code = selector_six(
        std::ptr::from_ref(&route) as usize,
        fake_send as unsafe extern "C" fn() as usize,
        fake_case as unsafe extern "C" fn() as usize,
    );
    let page = unsafe {
        VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
    };
    assert!(!page.is_null());
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast::<u8>(), code.len()) };
    for (group, gain) in [(u32::MAX, 0.75f32), (17, 0.3)] {
        route.store(group, Ordering::SeqCst);
        let p = run(page as usize, gain);
        assert_eq!(p.send_calls, 1);
        assert_eq!(p.send_group, group);
        assert_eq!(p.send_gain, gain + gain);
        assert_eq!(p.send_channel, 0);
        assert_eq!(p.send_sends, p.sends);
        assert_eq!(p.regs_out, p.regs_in);
        assert_eq!(p.xmm_out, p.xmm_in);
        assert_eq!(p.rdi_out, p.sends);
        assert_eq!(p.xmm6_out, gain.to_bits());
        assert_eq!(p.rsp_in % 16, 0);
        assert_eq!(p.rsp_out, p.rsp_in);
        assert_eq!((p.send_rsp + 8) % 16, 0);
        assert_eq!(p.send_rsp + 8, p.rsp_in - 5 * 8 - 0x48);
    }
    unsafe { VirtualFree(page, 0, MEM_RELEASE) };
}
