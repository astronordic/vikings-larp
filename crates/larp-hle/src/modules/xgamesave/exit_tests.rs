use std::time::Duration;

use super::*;

#[test]
fn a_gpu_failure_waits_for_the_accepted_save() {
    let code = end_with_a_save_under_way("a_gpu_failure_waits_for_the_accepted_save", || {
        crate::modules::d3d12x::host_gpu_failed("a test")
    });
    assert_eq!(code, Some(0x887A_0005_u32 as i32));
}

#[test]
fn a_title_that_aborts_waits_for_the_accepted_save() {
    end_with_a_save_under_way("a_title_that_aborts_waits_for_the_accepted_save", || crate::modules::kernel::abort());
}

#[test]
fn a_title_that_terminates_waits_for_the_accepted_save() {
    end_with_a_save_under_way("a_title_that_terminates_waits_for_the_accepted_save", || {
        crate::modules::kernel::terminate()
    });
}

#[test]
fn an_invalid_parameter_waits_for_the_accepted_save() {
    end_with_a_save_under_way("an_invalid_parameter_waits_for_the_accepted_save", || {
        crate::modules::kernel::_invalid_parameter_noinfo_noreturn()
    });
}

/// The exit code of `end`, run while an accepted save is being written: it has to be on disk.
fn end_with_a_save_under_way(name: &str, end: fn() -> !) -> Option<i32> {
    // This ends the process: it runs in one of its own.
    const CHILD: &str = "LARP_TEST_END_WITH_SAVE";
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
        end();
    }
    let saved = std::env::temp_dir().join(format!("larp-end-{name}-{}", std::process::id()));
    let test = format!("{}::{name}", module_path!());
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test.split_once("::").unwrap().1])
        .env(CHILD, &saved)
        .status()
        .unwrap();
    assert!(std::fs::remove_file(saved).is_ok(), "the save was cut off");
    status.code()
}
