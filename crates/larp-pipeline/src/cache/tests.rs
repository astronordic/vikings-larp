use super::{Cache, CacheKey};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

/// A fresh cache root outside the source tree, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("larp-cache-{name}-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Every file below `dir`, relative to it.
fn files(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        for entry in std::fs::read_dir(&next).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                found.push(path.strip_prefix(dir).unwrap().to_path_buf());
            }
        }
    }
    found
}

#[test]
fn the_key_depends_on_the_converter_its_version_and_the_input() {
    let key = CacheKey::for_version("a", 1, b"input");
    assert_eq!(key.0, blake3::hash(b"a\0\x01\0\0\0input"));
    assert_ne!(key, CacheKey::for_version("b", 1, b"input"));
    assert_ne!(key, CacheKey::for_version("a", 2, b"input"));
    assert_ne!(key, CacheKey::for_version("a", 1, b"inpu"));
    // The id ends where the input begins.
    assert_ne!(
        CacheKey::for_version("ab", 1, b""),
        CacheKey::for_version("a", 1, b"b")
    );
    assert_eq!(key.to_hex().len(), 64);
}

#[test]
fn failed_rename_cleans_up_and_the_next_store_can_publish() {
    let scratch = Scratch::new("rename");
    let cache = Cache::open(&scratch.0).unwrap();
    let key = CacheKey::for_version("reverse", 1, b"input");
    let path = cache.path_for(&key);
    std::fs::create_dir_all(&path).unwrap();
    assert!(cache.store(&key, b"tupni").is_err());
    assert!(files(&scratch.0).is_empty());
    std::fs::remove_dir(&path).unwrap();
    cache.store(&key, b"tupni").unwrap();
    assert_eq!(std::fs::read(path).unwrap(), b"tupni");
}

#[test]
fn a_locked_destination_only_counts_as_published_for_identical_bytes() {
    use std::os::windows::fs::OpenOptionsExt;

    let scratch = Scratch::new("locked");
    let cache = Cache::open(&scratch.0).unwrap();
    let key = CacheKey::for_version("reverse", 1, b"input");
    cache.store(&key, b"tupni").unwrap();
    let path = cache.path_for(&key);
    let _reader = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(1) // FILE_SHARE_READ without FILE_SHARE_DELETE
        .open(&path)
        .unwrap();
    cache.store(&key, b"tupni").unwrap();
    assert!(cache.store(&key, b"other").is_err());
    assert_eq!(std::fs::read(path).unwrap(), b"tupni");
    assert_eq!(files(&scratch.0).len(), 1);
}

#[test]
fn threads_storing_the_same_output_all_read_it_whole() {
    let scratch = Scratch::new("threads");
    let cache = Cache::open(&scratch.0).unwrap();
    let key = CacheKey::for_version("reverse", 1, b"input");
    let output: Vec<_> = (0..=255u8).cycle().take(1 << 16).collect();
    let start = std::sync::Barrier::new(8);

    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                start.wait();
                cache.store(&key, &output).unwrap();
                assert_eq!(std::fs::read(cache.path_for(&key)).unwrap(), output);
            });
        }
    });
    assert_eq!(files(&scratch.0).len(), 1);
}

#[test]
fn streamed_parts_give_the_key_of_their_concatenation() {
    let parts: [&[u8]; 4] = [b"build", &[1], b"", b"container"];
    assert_eq!(
        CacheKey::for_version_parts("shader.dxil", 2, &parts),
        CacheKey::for_version("shader.dxil", 2, &parts.concat())
    );
    assert_eq!(
        CacheKey::for_version_parts("a", 1, &[]),
        CacheKey::for_version("a", 1, b"")
    );
    // Moving bytes between parts does not change the key (it is the
    // concatenation's), changing the bytes does.
    assert_eq!(
        CacheKey::for_version_parts("a", 1, &[b"ab", b"c"]),
        CacheKey::for_version_parts("a", 1, &[b"a", b"bc"])
    );
    assert_ne!(
        CacheKey::for_version_parts("a", 1, &[b"ab", b"c"]),
        CacheKey::for_version_parts("a", 1, &[b"ab", b"d"])
    );
}

#[test]
fn a_bucket_is_made_once_and_again_after_it_was_removed() {
    let scratch = Scratch::new("buckets");
    let cache = Cache::open(&scratch.0).unwrap();
    let key = CacheKey::for_version("reverse", 1, b"one");
    let bucket = Cache::bucket(&key);
    assert!(!cache.made[bucket].load(Ordering::Relaxed));
    cache.store(&key, b"eno").unwrap();
    assert!(cache.made[bucket].load(Ordering::Relaxed));
    // A clone shares what was made.
    assert!(cache.clone().made[bucket].load(Ordering::Relaxed));
    // Another key of the same bucket needs no folder made.
    let sibling = (0u32..)
        .map(|n| CacheKey::for_version("reverse", 1, &n.to_le_bytes()))
        .find(|k| Cache::bucket(k) == bucket && *k != key)
        .unwrap();
    cache.store(&sibling, b"two").unwrap();
    // The cache is cleared while it runs: the next store makes the bucket again.
    std::fs::remove_dir_all(cache.path_for(&key).parent().unwrap()).unwrap();
    cache.store(&key, b"eno").unwrap();
    assert_eq!(std::fs::read(cache.path_for(&key)).unwrap(), b"eno");
    assert_eq!(files(&scratch.0).len(), 1);
}

#[test]
fn many_stores_share_their_buckets() {
    let scratch = Scratch::new("many");
    let cache = Cache::open(&scratch.0).unwrap();
    let keys: Vec<_> = (0u32..2048).map(|n| CacheKey::for_version("n", 1, &n.to_le_bytes())).collect();
    std::thread::scope(|scope| {
        for chunk in keys.chunks(256) {
            let cache = &cache;
            scope.spawn(move || {
                for key in chunk {
                    cache.store(key, key.as_bytes()).unwrap();
                }
            });
        }
    });
    for key in &keys {
        assert_eq!(std::fs::read(cache.path_for(key)).unwrap(), key.as_bytes());
    }
    assert_eq!(files(&scratch.0).len(), keys.len());
    assert!(cache.made.iter().all(|made| made.load(Ordering::Relaxed)));
}

#[test]
fn a_cache_inside_the_source_tree_is_refused_and_not_created() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("larp-cache-test-refused");
    assert!(Cache::open(&root).is_err());
    assert!(!root.exists());
}
