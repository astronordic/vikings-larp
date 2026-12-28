use super::*;
use std::process::Command;
use std::time::Duration;

const NAME: &str = "0123456789abcdef0123456789abcdef";
const SECOND: &str = "fedcba9876543210fedcba9876543210";
const WAIT: Duration = Duration::from_secs(10);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "larp-blob-io-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn store(&self, enabled: bool) -> BlobStore {
        BlobStore::open_with(&self.0, 1 << 20, enabled)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn put(store: &BlobStore, name: &str, bytes: &[u8]) {
    assert!(store.write(name, bytes.into(), true, WAIT).unwrap());
    assert_eq!(store.read(name), ReadOutcome::Hit(bytes.to_vec()));
    assert!(store.flush(WAIT));
}

#[test]
fn packed_reads_skip_legacy_probes_and_match_lmb_wire_format() {
    let dir = TempDir::new();
    let bytes = b"compiled driver PSO with a nonaligned length";
    put(&dir.store(true), NAME, bytes);
    let mut files: Vec<_> = fs::read_dir(&dir.0)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    files.sort();
    assert_eq!(files, ["blobs.data", "blobs.index", "blobs.lock"]);
    let data = fs::read(dir.0.join("blobs.data")).unwrap();
    assert_eq!(&data[52..56], b"LPKR");
    assert_eq!(&data[56..88], blake3::hash(NAME.as_bytes()).as_bytes());
    assert_eq!(&data[88..92], &(bytes.len() as u32).to_le_bytes());
    assert_eq!(
        &data[92..96],
        &zlib_rs::crc32::crc32(0, bytes).to_le_bytes()
    );
    assert_eq!(&data[100..], bytes);
    let store = dir.store(true);
    assert!(store.contains(NAME, || panic!("legacy probe on pack hit")));
    assert_eq!(store.read(NAME), ReadOutcome::Hit(bytes.to_vec()));
    store.invalidate(NAME);
    assert_eq!(store.read(NAME), ReadOutcome::Miss);
    assert!(store.flush(WAIT));
    drop(store);
    assert_eq!(dir.store(true).read(NAME), ReadOutcome::Miss);
}

#[test]
fn legacy_hits_migrate_and_driver_replacements_win_after_reopen() {
    let dir = TempDir::new();
    let old = dir.store(false);
    put(&old, NAME, b"legacy");
    let path = dir.0.join("01").join(&NAME[2..]);
    assert_eq!(&fs::read(&path).unwrap()[..8], TAG);
    assert!(!dir.0.join("blobs.data").exists());
    let pack = dir.store(true);
    assert!(pack.contains(NAME, || path.exists()));
    assert_eq!(pack.read(NAME), ReadOutcome::Hit(b"legacy".to_vec()));
    assert!(pack.flush(WAIT));
    drop(pack);
    let pack = dir.store(true);
    assert!(pack.contains(NAME, || false));
    put(&pack, NAME, b"recompiled");
    drop(pack);
    assert_eq!(
        dir.store(true).read(NAME),
        ReadOutcome::Hit(b"recompiled".to_vec())
    );
    assert_eq!(old.read(NAME), ReadOutcome::Hit(b"legacy".to_vec()));
}

#[test]
fn malformed_loose_blobs_are_never_promoted() {
    let dir = TempDir::new();
    let path = dir.0.join(format!("{NAME}.blob"));
    write_legacy(&path, b"payload").unwrap();
    let original = fs::read(&path).unwrap();
    let store = dir.store(true);
    for at in [0, 8, 16, HEADER] {
        let mut corrupt = original.clone();
        corrupt[at] ^= 1;
        fs::write(&path, corrupt).unwrap();
        assert_eq!(store.read(NAME), ReadOutcome::Corrupt);
    }
    for n in [0, HEADER - 1, HEADER, original.len() - 1] {
        fs::write(&path, &original[..n]).unwrap();
        assert_eq!(store.read(NAME), ReadOutcome::Corrupt);
    }
    assert!(!store.contains(NAME, || false));
    fs::write(&path, original).unwrap();
    assert_eq!(store.read(NAME), ReadOutcome::Hit(b"payload".to_vec()));
    assert!(store.contains(NAME, || false));
}

#[test]
fn missing_last_payload_byte_recovers_prefix_and_falls_back_to_legacy() {
    let dir = TempDir::new();
    put(&dir.store(false), SECOND, b"fallback");
    let store = dir.store(true);
    put(&store, NAME, b"intact");
    put(&store, SECOND, b"lost");
    drop(store);
    let path = dir.0.join("blobs.data");
    let file = File::options().write(true).open(&path).unwrap();
    file.set_len(file.metadata().unwrap().len() - 1).unwrap();
    drop(file);
    let recovered = dir.store(true);
    assert_eq!(recovered.read(NAME), ReadOutcome::Hit(b"intact".to_vec()));
    assert_eq!(
        recovered.read(SECOND),
        ReadOutcome::Hit(b"fallback".to_vec())
    );
    assert!(recovered.flush(WAIT));
    drop(recovered);
    assert!(dir.store(true).contains(SECOND, || false));
}

#[test]
fn the_environment_switch_turns_the_pack_off() {
    // Isolate OnceLock and the process environment from other tests.
    const CHILD: &str = "LARP_TEST_BLOB_DISK_SWITCHES";
    if let Ok(expected) = std::env::var(CHILD) {
        let dir = TempDir::new();
        let store = BlobStore::open(&dir.0, 1 << 20);
        put(&store, NAME, b"test");
        assert_eq!(dir.0.join("blobs.data").exists(), expected == "1");
        return;
    }
    for expected in ["1", "0"] {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args([
            "--exact",
            "pipeline::blobs_pack::disk::tests::the_environment_switch_turns_the_pack_off",
        ])
        .env(CHILD, expected)
        .env_remove("LARP_PACKFILE_CACHE");
        if expected == "0" {
            cmd.env("LARP_PACKFILE_CACHE", "0");
        }
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    }
}
