use std::collections::HashSet;
use std::sync::atomic::{AtomicU32, Ordering};

use super::*;

fn list(roots: &[Vec<u8>]) -> Vec<u8> {
    let mut out = TAG.to_vec();
    for root in roots {
        out.extend_from_slice(&(root.len() as u32).to_le_bytes());
        out.extend_from_slice(root);
    }
    out
}

fn fixture(label: &str) -> PathBuf {
    static N: AtomicU32 = AtomicU32::new(0);
    let dir = std::env::temp_dir().join(format!(
        "larp-roots-{label}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn vicroot1_round_trips_and_ignores_foreign_or_damaged_tails() {
    let roots = vec![b"one".to_vec(), vec![0u8; 300], b"x".to_vec()];
    let bytes = list(&roots);
    let (parsed, whole) = parse(&bytes);
    assert_eq!(whole, bytes.len());
    assert_eq!(parsed, roots.iter().map(Vec::as_slice).collect::<Vec<_>>());
    // A half-written record (a kill mid-append) is cut off.
    let mut torn = bytes.clone();
    torn.extend_from_slice(&10u32.to_le_bytes());
    torn.extend_from_slice(b"short");
    assert_eq!(parse(&torn), (parsed.clone(), bytes.len()));
    // A half-written length too.
    let mut torn = bytes.clone();
    torn.extend_from_slice(&[7, 0]);
    assert_eq!(parse(&torn).1, bytes.len());
    // Zero and absurd lengths are damage, not records.
    for len in [0u32, u32::MAX] {
        let mut damaged = bytes.clone();
        damaged.extend_from_slice(&len.to_le_bytes());
        damaged.extend_from_slice(&[1; 16]);
        assert_eq!(parse(&damaged).1, bytes.len());
    }
    // Not ours, or empty: nothing listed, nothing whole.
    assert_eq!(parse(b"VICROOT2\x01\0\0\0a"), (Vec::new(), 0));
    assert_eq!(parse(b""), (Vec::new(), 0));
    assert_eq!(parse(TAG), (Vec::new(), TAG.len()));
}

#[test]
fn a_run_makes_the_listed_in_order_dedups_and_appends_only_new() {
    let dir = fixture("order");
    let earlier = vec![b"b".to_vec(), b"a".to_vec(), b"c".to_vec()];
    let mut file = list(&earlier);
    // A kill left half of a fourth.
    file.extend_from_slice(&9u32.to_le_bytes());
    file.extend_from_slice(b"hal");
    std::fs::write(dir.join(FILE), &file).unwrap();

    let mut order = Vec::new();
    let (mut registry, refused) = Registry::<u32>::listed(Some(&dir), |bytes| {
        order.push(bytes.to_vec());
        if bytes == b"c" { Err(windows::core::Error::empty()) } else { Ok(order.len() as u32) }
    });
    assert_eq!(order, earlier, "made again in the order first made");
    assert_eq!(refused, 1);
    // The torn tail is cut at startup.
    assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), list(&earlier));

    let mut made = 0;
    // Listed and made: the same object, never made again.
    assert_eq!(registry.get(b"b", |_| { made += 1; Ok(99) }).unwrap(), 1);
    assert_eq!(registry.get(b"a", |_| { made += 1; Ok(99) }).unwrap(), 2);
    assert_eq!(made, 0);
    // Listed but refused at startup: made now, not listed twice.
    assert_eq!(registry.get(b"c", |_| Ok(7)).unwrap(), 7);
    // New: made once and appended once.
    assert_eq!(registry.get(b"new", |_| Ok(8)).unwrap(), 8);
    assert_eq!(registry.get(b"new", |_| panic!("made twice")).unwrap(), 8);
    // A refused creation is not kept or listed.
    assert!(registry.get(b"bad", |_| Err(windows::core::Error::empty())).is_err());
    let bytes = std::fs::read(dir.join(FILE)).unwrap();
    let (listed, whole) = parse(&bytes);
    assert_eq!(whole, bytes.len());
    assert_eq!(listed, [&b"b"[..], b"a", b"c", b"new"]);

    // The next run makes all four in that order.
    let mut next = Vec::new();
    let (registry, refused) = Registry::<u32>::listed(Some(&dir), |bytes| {
        next.push(bytes.to_vec());
        Ok(0)
    });
    assert_eq!((registry.made.len(), refused), (4, 0));
    assert_eq!(next, [b"b".to_vec(), b"a".to_vec(), b"c".to_vec(), b"new".to_vec()]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn replay_keeps_one_object_per_shared_signature_across_many_pipelines() {
    let dir = fixture("shared");
    let roots = (0..32u32).map(|id| id.to_le_bytes().to_vec()).collect::<Vec<_>>();
    let bytes = list(&roots);
    std::fs::write(dir.join(FILE), &bytes).unwrap();
    let (mut registry, refused) = Registry::listed(Some(&dir), |bytes| {
        Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
    });
    assert_eq!(refused, 0);
    for i in 0..100_000 {
        let key = (i * 13) % roots.len();
        assert_eq!(registry.get(&roots[key], |_| panic!("duplicate creation")).unwrap(), key as u32);
    }
    assert_eq!(registry.made.len(), roots.len());
    assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), bytes);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_first_start_makes_the_folder_and_keeps_its_order() {
    let dir = fixture("first").join("cache").join("pipelines");
    let (mut registry, refused) = Registry::<u8>::listed(Some(&dir), |_| panic!("nothing listed"));
    assert_eq!((refused, registry.dir.as_deref()), (0, Some(dir.as_path())));
    registry.get(b"b", |_| Ok(1)).unwrap();
    registry.get(b"a", |_| Ok(2)).unwrap();
    assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), list(&[b"b".to_vec(), b"a".to_vec()]));
    let _ = std::fs::remove_dir_all(dir.parent().unwrap().parent().unwrap());
}

#[test]
fn without_a_cache_folder_roots_are_kept_but_not_listed() {
    let (mut registry, refused) = Registry::<u8>::listed(None, |_| panic!("nothing listed"));
    assert_eq!(refused, 0);
    assert_eq!(registry.get(b"r", |_| Ok(1)).unwrap(), 1);
    assert_eq!(registry.get(b"r", |_| Ok(2)).unwrap(), 1);
    assert!(registry.dir.is_none());
}

#[test]
fn appends_read_only_the_tail_and_see_other_writers() {
    let dir = fixture("tail");
    let (mut a, mut b) = (Known::default(), Known::default());
    append(&dir, b"one", &mut a).unwrap();
    assert_eq!(a.seen, TAG.len() + 4 + 3);
    // Another writer appends two; `a` learns of them from the tail.
    append(&dir, b"two", &mut b).unwrap();
    append(&dir, b"three", &mut b).unwrap();
    append(&dir, b"two", &mut a).unwrap();
    append(&dir, b"one", &mut b).unwrap();
    let bytes = std::fs::read(dir.join(FILE)).unwrap();
    assert_eq!(parse(&bytes).0, [&b"one"[..], b"two", b"three"]);
    assert_eq!((a.seen, b.seen), (bytes.len(), bytes.len()));
    // A torn tail from a killed writer is cut, not read past.
    let mut torn = bytes.clone();
    torn.extend_from_slice(&40u32.to_le_bytes());
    torn.extend_from_slice(b"half");
    std::fs::write(dir.join(FILE), &torn).unwrap();
    append(&dir, b"four", &mut a).unwrap();
    assert_eq!(parse(&std::fs::read(dir.join(FILE)).unwrap()).0, [&b"one"[..], b"two", b"three", b"four"]);
    // A file replaced by a shorter one is read again whole.
    std::fs::write(dir.join(FILE), list(&[b"x".to_vec()])).unwrap();
    append(&dir, b"one", &mut a).unwrap();
    let bytes = std::fs::read(dir.join(FILE)).unwrap();
    assert_eq!(parse(&bytes), (vec![&b"x"[..], b"one"], bytes.len()));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_foreign_file_is_replaced_by_a_tagged_list() {
    let dir = fixture("foreign");
    std::fs::write(dir.join(FILE), b"not a root list at all").unwrap();
    let (mut registry, _) = Registry::<u8>::listed(Some(&dir), |_| panic!("nothing whole"));
    registry.get(b"r1", |_| Ok(1)).unwrap();
    assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), list(&[b"r1".to_vec()]));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn racing_appends_under_the_lock_keep_every_root_signature_once() {
    let dir = fixture("race");
    let ours: Vec<Vec<u8>> = (0..4u8).flat_map(|t| (0..8u8).map(move |i| vec![b'g', t, i])).collect();
    let shared: Vec<Vec<u8>> = (0..6u8).map(|i| vec![b's', i]).collect();
    let expected: HashSet<Vec<u8>> = ours.iter().chain(&shared).cloned().collect();
    for _ in 0..10 {
        let _ = std::fs::remove_file(dir.join(FILE));
        std::thread::scope(|s| {
            for chunk in ours.chunks(8) {
                let (dir, shared) = (&dir, &shared);
                s.spawn(move || {
                    // Each thread stands for a process with its own
                    // knowledge of the file.
                    let mut known = Known::default();
                    for root in chunk.iter().chain(shared) {
                        append(dir, root, &mut known).unwrap();
                        append(dir, root, &mut known).unwrap();
                        // And one that knows nothing reads it all.
                        append(dir, root, &mut Known::default()).unwrap();
                    }
                });
            }
        });
        let bytes = std::fs::read(dir.join(FILE)).unwrap();
        let (listed, whole) = parse(&bytes);
        assert_eq!(whole, bytes.len());
        assert_eq!(listed.len(), expected.len(), "each listed once");
        let listed: HashSet<Vec<u8>> = listed.into_iter().map(<[u8]>::to_vec).collect();
        assert_eq!(listed, expected);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
