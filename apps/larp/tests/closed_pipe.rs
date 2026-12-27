//! The launcher reads what the program prints through pipes, and it can end first.

use std::process::Command;

/// A pipe nobody reads.
fn closed() -> std::io::PipeWriter {
    std::io::pipe().unwrap().1
}

#[test]
fn printing_to_a_closed_pipe_does_not_end_the_program() {
    let dir = std::env::temp_dir().join(format!("larp-closed-pipe-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_vikings-larp"))
        .arg("config")
        .env("LARP_CACHE_DIR", dir.join("cache"))
        .env("LARP_DATA_DIR", dir.join("data"))
        .env_remove("LARP_GAME_DIR")
        .stdout(closed())
        .stderr(closed())
        .status()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(status.success(), "{status}");
}
