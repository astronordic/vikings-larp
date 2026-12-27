use std::time::Duration;

use super::*;

#[test]
fn a_gpu_failure_waits_for_the_accepted_save() {
    // The failure ends the process: it runs in one of its own.
    const CHILD: &str = "LARP_TEST_GPU_FAILURE";
    if let Some(saved) = std::env::var_os(CHILD) {
        let submitted = SAVES.schedule(
            || Ok(|_: HRESULT| -> Option<xasync::Background> { None }),
            move |_turn| {
                std::thread::sleep(Duration::from_millis(500));
                std::fs::write(saved, b"").unwrap();
                S_OK
            },
        );
        assert_eq!(submitted, S_OK);
        crate::modules::d3d12x::host_gpu_failed("a test");
    }
    let saved = std::env::temp_dir().join(format!("larp-gpu-failure-{}", std::process::id()));
    let test = concat!(module_path!(), "::a_gpu_failure_waits_for_the_accepted_save");
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test.split_once("::").unwrap().1])
        .env(CHILD, &saved)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(0x887A_0005_u32 as i32));
    assert!(std::fs::remove_file(saved).is_ok(), "the save was cut off");
}
