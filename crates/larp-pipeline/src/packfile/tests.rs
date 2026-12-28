use super::*;
use std::sync::Barrier;

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "larp-packfile-test-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn key(i: u64) -> [u8; 32] {
    *blake3::hash(&i.to_le_bytes()).as_bytes()
}

fn scope(tag: &str) -> [u8; 32] {
    *blake3::hash(tag.as_bytes()).as_bytes()
}

#[test]
fn crc32_matches_zlib_across_chunk_boundaries() {
    let input = b"123456789";
    assert_eq!(crc32(&[]), 0);
    for split in 0..=input.len() {
        assert_eq!(
            extend_crc32(crc32(&input[..split]), &input[split..]),
            0xcbf4_3926
        );
    }
}

#[test]
fn a_full_length_uncommitted_tail_with_bad_crc_preserves_the_previous_value() {
    let dir = TempDir::new("torn-replacement");
    let sc = scope("torn-replacement");
    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    store.put(key(1), b"good".to_vec()).unwrap();
    store.flush().unwrap();
    drop(store);

    let path = dir.0.join("blobs.data");
    let mut data = OpenOptions::new().append(true).open(&path).unwrap();
    let good_end = data.metadata().unwrap().len();
    let header = encode_data_head(LIVE_RECORD_MAGIC, &key(1), 4, crc32(b"next"));
    data.write_all(&header).unwrap();
    data.write_all(b"ne\0\0").unwrap();
    drop(data);

    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(store.get(&key(1)).unwrap(), b"good");
    assert_eq!(std::fs::metadata(path).unwrap().len(), good_end);
    assert_eq!(
        store.open_stats().truncated_data_bytes,
        DATA_RECORD_HEAD as u64 + 4
    );
    store.put(key(1), b"next".to_vec()).unwrap();
    drop(store);
    let reopened = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(reopened.get(&key(1)).unwrap(), b"next");
}

#[test]
fn env_switch_defaults_on_and_disables_cleanly() {
    assert!(packfile_cache_switch(None));
    assert!(packfile_cache_switch(Some("1")));
    assert!(packfile_cache_switch(Some("true")));
    assert!(packfile_cache_switch(Some("")));
    assert!(!packfile_cache_switch(Some("0")));
    assert!(!packfile_cache_switch(Some(" 0 ")));
    assert!(!packfile_cache_switch(Some("false")));
    assert!(!packfile_cache_switch(Some("FALSE")));
    assert!(!packfile_cache_switch(Some("off")));
    assert!(!packfile_cache_switch(Some("OFF")));
}

#[test]
fn append_flush_and_reopen_roundtrip() {
    let dir = TempDir::new("roundtrip");
    let sc = scope("shaders-v1");
    {
        let store = PackfileStore::open(&dir.0, "shaders", sc).unwrap();
        for i in 0..200u64 {
            let payload = format!("payload-{i:04}").into_bytes();
            store.put(key(i), payload).unwrap();
        }
        store.flush().unwrap();
        assert_eq!(store.len(), 200);
        for i in 0..200u64 {
            assert_eq!(
                store.get(&key(i)).unwrap(),
                format!("payload-{i:04}").as_bytes()
            );
        }
    }
    let reopened = PackfileStore::open(&dir.0, "shaders", sc).unwrap();
    assert!(!reopened.open_stats().rebuilt_index);
    assert_eq!(reopened.len(), 200);
    for i in 0..200u64 {
        assert_eq!(
            reopened.get(&key(i)).unwrap(),
            format!("payload-{i:04}").as_bytes()
        );
    }
    let mut names: Vec<String> = std::fs::read_dir(&dir.0)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(names, ["shaders.data", "shaders.index", "shaders.lock"]);
}

fn held_writer(max_queue_bytes: u64) -> (PackfileOptions, Arc<(Mutex<bool>, Condvar)>) {
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let held = Arc::clone(&gate);
    let options = PackfileOptions {
        max_queue_bytes,
        before_batch: Some(WriterHook(Arc::new(move || {
            let (open, turned) = &*held;
            let mut open = open.lock().unwrap();
            while !*open {
                open = turned.wait(open).unwrap();
            }
        }))),
        ..PackfileOptions::default()
    };
    (options, gate)
}

fn release(gate: &(Mutex<bool>, Condvar)) {
    *gate.0.lock().unwrap() = true;
    gate.1.notify_all();
}

#[test]
fn a_full_queue_waits_for_room_and_persists_every_put_it_accepts() {
    let dir = TempDir::new("wait-room");
    let sc = scope("wait-room");
    let (options, gate) = held_writer(1 << 20);
    let store =
        Arc::new(PackfileStore::open_with_options(&dir.0, "blobs", sc, options).unwrap());
    let blob = |b: u8| Arc::<[u8]>::from(vec![b; 768 << 10]);

    assert!(store.try_put(key(1), blob(1), true));
    assert!(!store.try_put(key(2), blob(2), true));
    assert!(!store.put_waiting(key(2), blob(2), true, Duration::from_secs(30), || false));
    assert!(!store.put_waiting(key(2), blob(2), true, Duration::from_millis(30), || true));
    assert_eq!(store.dropped_puts(), 3);

    let waiting = {
        let store = Arc::clone(&store);
        thread::spawn(move || {
            store.put_waiting(key(2), blob(2), true, Duration::from_secs(30), || true)
        })
    };
    thread::sleep(Duration::from_millis(50));
    assert!(!waiting.is_finished());
    release(&gate);
    assert!(waiting.join().unwrap());
    store.flush().unwrap();
    assert_eq!(store.dropped_puts(), 3);
    drop(Arc::into_inner(store).unwrap());

    let reopened = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(reopened.get(&key(1)).unwrap(), vec![1u8; 768 << 10]);
    assert_eq!(reopened.get(&key(2)).unwrap(), vec![2u8; 768 << 10]);
}

#[test]
fn borrowed_puts_copy_only_after_admission_and_tiny_puts_have_a_job_cap() {
    let dir = TempDir::new("put-cap");
    let (options, gate) = held_writer(1 << 20);
    let store =
        PackfileStore::open_with_options(&dir.0, "blobs", scope("put-cap"), options).unwrap();

    let first = key(1);
    let filled = (0..MAX_QUEUED_PUTS)
        .all(|_| store.put_bytes_waiting(first, b"a", true, Duration::ZERO, || false));
    let copied = std::cell::Cell::new(false);
    let copy = || {
        copied.set(true);
        Arc::from(&b"b"[..])
    };
    let rejected = !store.put_waiting_with(key(2), 1, copy, true, Duration::ZERO, || false);
    let duplicate = store.put_waiting_with(first, 1, copy, false, Duration::ZERO, || false);
    release(&gate);
    assert!(filled && rejected && duplicate);
    assert!(!copied.get(), "rejected and duplicate puts must not copy");
    store.flush().unwrap();
    assert!(store.put_bytes_waiting(key(2), b"b", true, Duration::ZERO, || false));
    assert_eq!(store.get(&key(2)).as_deref(), Some(&b"b"[..]));
}

#[test]
fn a_waiting_put_gives_up_when_the_store_closes_or_only_reads() {
    let dir = TempDir::new("wait-closed");
    let sc = scope("wait-closed");
    let owner = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    let reader = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert!(reader.is_read_only());
    assert!(!reader.put_waiting(
        key(1),
        Arc::from(vec![1u8; 8]),
        true,
        Duration::from_secs(30),
        || true
    ));
    assert!(!reader.try_put(key(1), Arc::from(vec![1u8; 8]), true));
    assert!(reader.put(key(1), vec![1u8; 8]).is_err());
    assert_eq!(reader.dropped_puts(), 2);
    assert!(owner.try_put(key(1), Arc::from(vec![1u8; 8]), true));
}

#[test]
fn a_second_handle_on_the_same_dir_reads_but_never_truncates_merges_or_appends() {
    let dir = TempDir::new("two-handles");
    let sc = scope("two-handles");
    let owner = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert!(!owner.is_read_only());
    for i in 0..20u64 {
        owner.put(key(i), vec![i as u8; 300]).unwrap();
    }
    owner.flush().unwrap();
    let data_path = dir.0.join("blobs.data");
    let index_path = dir.0.join("blobs.index");
    OpenOptions::new()
        .append(true)
        .open(&data_path)
        .unwrap()
        .write_all(&[0xEE; 7])
        .unwrap();
    let data_before = std::fs::read(&data_path).unwrap();
    let index_before = std::fs::read(&index_path).unwrap();
    let mut shard = PackfileShardWriter::create(&dir.0, "blobs", sc, 77).unwrap();
    shard.append(key(100), b"from-a-shard").unwrap();
    let shard_path = shard.finish().unwrap();

    let second = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert!(second.is_read_only());
    assert_eq!(second.len(), 20);
    for i in 0..20u64 {
        assert_eq!(second.get(&key(i)).unwrap(), vec![i as u8; 300]);
    }
    assert!(second.get(&key(100)).is_none());
    assert!(!second.try_put(key(50), Arc::from(vec![5u8; 10]), true));
    assert!(second.put(key(50), vec![5u8; 10]).is_err());
    second.delete(key(1));
    second.flush().unwrap();
    assert!(second.flush_timeout(Duration::from_millis(10)).unwrap());
    assert!(second.compact().is_err());
    drop(second);

    assert_eq!(std::fs::read(&data_path).unwrap(), data_before);
    assert_eq!(std::fs::read(&index_path).unwrap(), index_before);
    assert!(shard_path.exists());
    owner.put(key(21), vec![21u8; 300]).unwrap();
    owner.flush().unwrap();
    drop(owner);

    let reopened = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert!(!reopened.is_read_only());
    assert_eq!(reopened.open_stats().merged_shards, 1);
    assert_eq!(reopened.len(), 22);
    assert_eq!(reopened.get(&key(1)).unwrap(), vec![1u8; 300]);
    assert_eq!(reopened.get(&key(21)).unwrap(), vec![21u8; 300]);
    assert_eq!(reopened.get(&key(100)).unwrap(), b"from-a-shard");
    assert!(!shard_path.exists());
}

#[test]
fn a_read_only_handle_rebuilds_a_bad_index_in_memory_only() {
    let dir = TempDir::new("ro-rebuild");
    let sc = scope("ro-rebuild");
    let owner = PackfileStore::open(&dir.0, "shaders", sc).unwrap();
    for i in 0..12u64 {
        owner.put(key(i), vec![i as u8; 90]).unwrap();
    }
    owner.flush().unwrap();
    let index_path = dir.0.join("shaders.index");
    let mut bad = std::fs::read(&index_path).unwrap();
    bad[FILE_HEADER_LEN as usize + INDEX_RECORD_LEN + 3] ^= 0xFF;
    std::fs::write(&index_path, &bad).unwrap();

    let reader = PackfileStore::open(&dir.0, "shaders", sc).unwrap();
    assert!(reader.is_read_only());
    assert!(reader.open_stats().rebuilt_index);
    assert_eq!(reader.len(), 12);
    for i in 0..12u64 {
        assert_eq!(reader.get(&key(i)).unwrap(), vec![i as u8; 90]);
    }
    drop(reader);
    assert_eq!(std::fs::read(&index_path).unwrap(), bad);
}

fn rebuild_leftovers(dir: &Path) -> Vec<String> {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.unwrap().file_name().into_string().ok())
        .filter(|n| n.contains(".index.rebuild."))
        .collect()
}

#[test]
fn a_corrupt_index_is_rebuilt_beside_the_live_one_and_keeps_every_data_record() {
    let dir = TempDir::new("rebuild-beside");
    let sc = scope("rebuild-beside");
    {
        let store = PackfileStore::open(&dir.0, "shaders", sc).unwrap();
        for i in 0..30u64 {
            store.put(key(i), vec![(i * 3) as u8; 200]).unwrap();
        }
        store.delete(key(7));
        store.flush().unwrap();
    }
    std::fs::write(dir.0.join("shaders.index.rebuild.1.2"), b"left by a crash").unwrap();
    let index_path = dir.0.join("shaders.index");
    let mut corrupt = std::fs::read(&index_path).unwrap();
    corrupt[FILE_HEADER_LEN as usize + INDEX_RECORD_LEN * 4 + 9] ^= 0xFF;
    std::fs::write(&index_path, &corrupt).unwrap();
    let earlier_index = dir.0.join("earlier-index");
    std::fs::hard_link(&index_path, &earlier_index).unwrap();

    let rebuilt = PackfileStore::open(&dir.0, "shaders", sc).unwrap();
    assert!(rebuilt.open_stats().rebuilt_index);
    assert_eq!(rebuilt.open_stats().truncated_data_bytes, 0);
    assert_eq!(rebuilt.len(), 29);
    assert!(rebuilt.get(&key(7)).is_none());
    for i in (0..30u64).filter(|&i| i != 7) {
        assert_eq!(rebuilt.get(&key(i)).unwrap(), vec![(i * 3) as u8; 200]);
    }
    assert_eq!(std::fs::read(&earlier_index).unwrap(), corrupt);
    assert!(rebuild_leftovers(&dir.0).is_empty());
    drop(rebuilt);

    let reopened = PackfileStore::open(&dir.0, "shaders", sc).unwrap();
    assert!(!reopened.open_stats().rebuilt_index);
    assert_eq!(reopened.len(), 29);
}

#[test]
fn records_written_after_the_last_index_entry_are_recovered_not_truncated() {
    let dir = TempDir::new("data-tail");
    let sc = scope("data-tail");
    let index_path = dir.0.join("blobs.index");
    {
        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        for i in 0..10u64 {
            store.put(key(i), vec![i as u8; 70]).unwrap();
        }
        store.flush().unwrap();
    }
    let short_index = std::fs::read(&index_path).unwrap();
    {
        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        for i in 10..15u64 {
            store.put(key(i), vec![i as u8; 70]).unwrap();
        }
        store.delete(key(2));
        store.flush().unwrap();
    }
    std::fs::write(&index_path, &short_index).unwrap();

    let recovered = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert!(!recovered.open_stats().rebuilt_index);
    assert_eq!(recovered.open_stats().truncated_data_bytes, 0);
    assert_eq!(recovered.len(), 14);
    assert!(recovered.get(&key(2)).is_none());
    for i in (0..15u64).filter(|&i| i != 2) {
        assert_eq!(recovered.get(&key(i)).unwrap(), vec![i as u8; 70]);
    }
    drop(recovered);
    let again = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(again.len(), 14);
    assert_eq!(
        std::fs::metadata(&index_path).unwrap().len(),
        FILE_HEADER_LEN + 16 * INDEX_RECORD_LEN as u64
    );
}

#[test]
fn concurrent_multithread_reads_while_writing() {
    let dir = TempDir::new("concurrent");
    let sc = scope("concurrent");
    let store = Arc::new(PackfileStore::open(&dir.0, "blobs", sc).unwrap());

    for i in 0..500u64 {
        let data = vec![(i % 251) as u8; 256 + (i as usize % 512)];
        store.put(key(i), data).unwrap();
    }
    store.flush().unwrap();

    let barrier = Arc::new(Barrier::new(10));
    std::thread::scope(|s| {
        for w in 0..2u64 {
            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            s.spawn(move || {
                barrier.wait();
                for i in 0..500u64 {
                    let k = key(1000 + w * 1000 + i);
                    let data = vec![((w * 31 + i) % 251) as u8; 128 + (i as usize % 300)];
                    store.put(k, data).unwrap();
                }
            });
        }
        for _ in 0..8 {
            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            s.spawn(move || {
                barrier.wait();
                for round in 0..4 {
                    for i in 0..500u64 {
                        let expected = vec![(i % 251) as u8; 256 + (i as usize % 512)];
                        let got = store.get(&key(i)).expect("existing key readable");
                        assert_eq!(got, expected, "mismatch on round {round} key {i}");
                    }
                }
            });
        }
    });

    store.flush().unwrap();
    assert_eq!(store.len(), 1500);
    assert_eq!(store.corrupt_reads(), 0);
}

#[test]
fn torn_tail_recovery_on_data_and_index() {
    let dir = TempDir::new("torn-tail");
    let sc = scope("torn");
    {
        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        for i in 0..50u64 {
            store.put(key(i), vec![i as u8; 64]).unwrap();
        }
        store.flush().unwrap();
    }

    {
        let mut df = OpenOptions::new()
            .append(true)
            .open(dir.0.join("blobs.data"))
            .unwrap();
        df.write_all(&[0xDE, 0xAD, 0xBE, 0xEF, 1, 2, 3, 4, 5, 6, 7])
            .unwrap();
        let mut ix = OpenOptions::new()
            .append(true)
            .open(dir.0.join("blobs.index"))
            .unwrap();
        ix.write_all(&[0xAA; 19]).unwrap();
    }

    let recovered = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert!(!recovered.open_stats().rebuilt_index);
    assert_eq!(recovered.open_stats().truncated_data_bytes, 11);
    assert_eq!(recovered.open_stats().truncated_index_bytes, 19);
    assert_eq!(recovered.len(), 50);
    for i in 0..50u64 {
        assert_eq!(recovered.get(&key(i)).unwrap(), vec![i as u8; 64]);
    }
    recovered.put(key(50), vec![50u8; 64]).unwrap();
    recovered.flush().unwrap();
    assert_eq!(recovered.get(&key(50)).unwrap(), vec![50u8; 64]);
}

#[test]
fn missing_or_corrupt_index_rebuilds_from_data() {
    let dir = TempDir::new("rebuild-idx");
    let sc = scope("rebuild");
    {
        let store = PackfileStore::open(&dir.0, "shaders", sc).unwrap();
        for i in 0..40u64 {
            store.put(key(i), vec![(i + 7) as u8; 100]).unwrap();
        }
        store.delete(key(5));
        store.delete(key(19));
        store.flush().unwrap();
    }

    std::fs::remove_file(dir.0.join("shaders.index")).unwrap();
    {
        let mut df = OpenOptions::new()
            .append(true)
            .open(dir.0.join("shaders.data"))
            .unwrap();
        df.write_all(b"LPKRpartial-torn-record").unwrap();
    }

    let rebuilt = PackfileStore::open(&dir.0, "shaders", sc).unwrap();
    assert!(rebuilt.open_stats().rebuilt_index);
    assert_eq!(rebuilt.len(), 38);
    assert!(rebuilt.get(&key(5)).is_none());
    assert!(rebuilt.get(&key(19)).is_none());
    for i in 0..40u64 {
        if i == 5 || i == 19 {
            continue;
        }
        assert_eq!(rebuilt.get(&key(i)).unwrap(), vec![(i + 7) as u8; 100]);
    }
    drop(rebuilt);

    let idx_path = dir.0.join("shaders.index");
    let mut idx_bytes = std::fs::read(&idx_path).unwrap();
    let mid = FILE_HEADER_LEN as usize + INDEX_RECORD_LEN * 3 + 5;
    idx_bytes[mid] ^= 0xFF;
    std::fs::write(&idx_path, idx_bytes).unwrap();

    let rebuilt2 = PackfileStore::open(&dir.0, "shaders", sc).unwrap();
    assert!(rebuilt2.open_stats().rebuilt_index);
    assert_eq!(rebuilt2.len(), 38);
    assert_eq!(rebuilt2.get(&key(0)).unwrap(), vec![7u8; 100]);
}

#[test]
fn corrupt_data_record_is_refused_and_never_returned() {
    let dir = TempDir::new("corrupt-refuse");
    let sc = scope("corrupt");
    {
        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        store.put(key(1), b"intact-payload-one".to_vec()).unwrap();
        store.put(key(2), b"intact-payload-two".to_vec()).unwrap();
        store.flush().unwrap();
    }

    let data_path = dir.0.join("blobs.data");
    let mut raw = std::fs::read(&data_path).unwrap();
    raw[FILE_HEADER_LEN as usize + DATA_RECORD_HEAD + 2] ^= 0x55;
    std::fs::write(&data_path, raw).unwrap();

    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(store.get_checked(&key(1)), ReadOutcome::Corrupt);
    assert_eq!(store.get(&key(1)), None);
    assert_eq!(store.corrupt_reads(), 1);
    assert_eq!(store.get_checked(&key(1)), ReadOutcome::Miss);
    assert_eq!(store.get(&key(2)).unwrap(), b"intact-payload-two");
}

#[test]
fn a_delete_then_non_replacing_put_in_one_batch_keeps_the_new_value() {
    let dir = TempDir::new("batch-overlay");
    let sc = scope("batch-overlay");
    {
        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        store.put(key(1), b"old".to_vec()).unwrap();
        store.flush().unwrap();
    }
    let (options, gate) = held_writer(1 << 20);
    let store = PackfileStore::open_with_options(&dir.0, "blobs", sc, options).unwrap();
    store.delete(key(1));
    assert!(store.try_put(key(1), Arc::from(&b"new"[..]), false));
    store.delete(key(2));
    assert!(store.try_put(key(2), Arc::from(&b"fresh"[..]), false));
    assert!(store.try_put(key(2), Arc::from(&b"ignored"[..]), false));
    release(&gate);
    store.flush().unwrap();
    assert_eq!(store.get(&key(1)).unwrap(), b"new");
    assert_eq!(store.get(&key(2)).unwrap(), b"fresh");
    drop(store);

    let reopened = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(reopened.get(&key(1)).unwrap(), b"new");
    assert_eq!(reopened.get(&key(2)).unwrap(), b"fresh");
}

#[test]
fn an_index_record_claiming_an_oversized_payload_is_rejected() {
    let dir = TempDir::new("oversized-index");
    let path = dir.0.join("blobs.index");
    let mut bytes = vec![0u8; FILE_HEADER_LEN as usize];
    let oversized = u32::try_from(MAX_PAYLOAD_LEN + 1).unwrap();
    bytes.extend_from_slice(&encode_index_record(&key(1), FILE_HEADER_LEN, oversized, 7));
    bytes.extend_from_slice(&encode_index_record(&key(2), FILE_HEADER_LEN, 4, 7));
    std::fs::write(&path, &bytes).unwrap();
    let index = File::open(&path).unwrap();
    let loaded = try_load_index(&index, bytes.len() as u64, u64::MAX / 2).unwrap();
    assert!(loaded.is_none());

    bytes.truncate(FILE_HEADER_LEN as usize);
    bytes.extend_from_slice(&encode_index_record(&key(2), FILE_HEADER_LEN, 4, 7));
    bytes.extend_from_slice(&encode_index_record(&key(1), FILE_HEADER_LEN, oversized, 7));
    std::fs::write(&path, &bytes).unwrap();
    let index = File::open(&path).unwrap();
    let (map, _, valid_end) = try_load_index(&index, bytes.len() as u64, u64::MAX / 2)
        .unwrap()
        .unwrap();
    assert_eq!(map.len(), 1);
    assert!(map.contains_key(&key(2)));
    assert_eq!(valid_end, FILE_HEADER_LEN + INDEX_RECORD_LEN as u64);
}

#[test]
fn a_huge_sparse_index_is_read_without_reserving_for_its_claimed_size() {
    let dir = TempDir::new("sparse-index");
    let path = dir.0.join("blobs.index");
    let file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let claimed = 256u64 << 30;
    // A sparse length can reserve actual space on NTFS. Supply the huge
    // metadata length to the loader but materialize only the first chunk.
    // Its first bad record must stop the scan without reading any further.
    file.set_len(FILE_HEADER_LEN + (INDEX_CHUNK_RECORDS * INDEX_RECORD_LEN) as u64)
        .unwrap();
    assert!(try_load_index(&file, claimed, claimed).unwrap().is_none());
}

#[test]
fn a_shard_larger_than_one_merge_chunk_merges_every_record() {
    let dir = TempDir::new("big-shard");
    let sc = scope("big-shard");
    let payload = |i: u64| vec![i as u8; 3 << 20];
    let shard_path = {
        let mut shard = PackfileShardWriter::create(&dir.0, "blobs", sc, 4242).unwrap();
        for i in 0..7u64 {
            shard.append(key(i), &payload(i)).unwrap();
        }
        shard.delete(key(3)).unwrap();
        shard.finish().unwrap()
    };
    {
        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        assert_eq!(store.open_stats().merged_shard_records, 8);
        assert!(!shard_path.exists());
    }
    let index_len = std::fs::metadata(dir.0.join("blobs.index")).unwrap().len();
    assert_eq!(index_len, FILE_HEADER_LEN + 8 * INDEX_RECORD_LEN as u64);
    let reopened = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert!(!reopened.open_stats().rebuilt_index);
    for i in 0..7u64 {
        if i == 3 {
            assert!(reopened.get(&key(i)).is_none());
        } else {
            assert_eq!(reopened.get(&key(i)).unwrap(), payload(i));
        }
    }
}

#[test]
fn multishard_merge_with_torn_tail_and_scope_filtering() {
    let dir = TempDir::new("shards");
    let sc = scope("merge-scope");
    let other_sc = scope("wrong-scope");

    {
        let mut s1 = PackfileShardWriter::create(&dir.0, "blobs", sc, 1001).unwrap();
        s1.append(key(1), b"from-shard-1").unwrap();
        s1.append(key(2), b"from-shard-1-b").unwrap();
        let p1 = s1.finish().unwrap();
        let mut f = OpenOptions::new().append(true).open(&p1).unwrap();
        f.write_all(b"LPKR\x01\x02\x03torn").unwrap();

        let mut s2 = PackfileShardWriter::create(&dir.0, "blobs", sc, 1002).unwrap();
        s2.append(key(3), b"from-shard-2").unwrap();
        s2.delete(key(2)).unwrap();
        s2.finish().unwrap();

        let mut bad_scope =
            PackfileShardWriter::create(&dir.0, "blobs", other_sc, 9999).unwrap();
        bad_scope.append(key(99), b"wrong-scope-data").unwrap();
        bad_scope.finish().unwrap();
    }

    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(store.open_stats().merged_shards, 2);
    assert_eq!(store.open_stats().merged_shard_records, 4);
    assert_eq!(store.get(&key(1)).unwrap(), b"from-shard-1");
    assert!(store.get(&key(2)).is_none());
    assert_eq!(store.get(&key(3)).unwrap(), b"from-shard-2");
    assert!(store.get(&key(99)).is_none());
    assert!(!dir.0.join("blobs.shard-1001.bin").exists());
    assert!(!dir.0.join("blobs.shard-1002.bin").exists());
    assert!(dir.0.join("blobs.shard-9999.bin").exists());
}

#[test]
fn scope_mismatch_isolates_and_resets_cleanly() {
    let dir = TempDir::new("scope");
    let sc_a = scope("scope-A");
    let sc_b = scope("scope-B");
    {
        let store = PackfileStore::open(&dir.0, "blobs", sc_a).unwrap();
        store.put(key(1), b"driver-a-blob".to_vec()).unwrap();
        store.flush().unwrap();
    }
    let store_b = PackfileStore::open(&dir.0, "blobs", sc_b).unwrap();
    assert!(store_b.open_stats().scope_reset);
    assert!(store_b.is_empty());
    assert!(store_b.get(&key(1)).is_none());
    store_b.put(key(2), b"driver-b-blob".to_vec()).unwrap();
    store_b.flush().unwrap();
    assert_eq!(store_b.get(&key(2)).unwrap(), b"driver-b-blob");
}

#[test]
fn compaction_reclaims_tombstones_and_overwrites_and_survives_reopen() {
    let dir = TempDir::new("compact");
    let sc = scope("compact");
    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();

    for i in 0..100u64 {
        store.put(key(i), vec![i as u8; 1024]).unwrap();
    }
    for i in 0..20u64 {
        store.put(key(i), vec![(i + 100) as u8; 512]).unwrap();
    }
    for i in 20..80u64 {
        store.delete(key(i));
    }
    store.flush().unwrap();
    assert_eq!(store.len(), 40);

    let stats = store.compact().unwrap();
    assert_eq!(stats.generation, 1);
    assert_eq!(stats.live_entries, 40);
    assert!(stats.dead_bytes_reclaimed > 60 * 1024);

    for i in 0..20u64 {
        assert_eq!(store.get(&key(i)).unwrap(), vec![(i + 100) as u8; 512]);
    }
    for i in 20..80u64 {
        assert!(store.get(&key(i)).is_none());
    }
    for i in 80..100u64 {
        assert_eq!(store.get(&key(i)).unwrap(), vec![i as u8; 1024]);
    }

    store.put(key(500), b"post-compact".to_vec()).unwrap();
    store.flush().unwrap();
    drop(store);

    let reopened = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(reopened.open_stats().generation, 1);
    assert_eq!(reopened.len(), 41);
    assert_eq!(reopened.get(&key(500)).unwrap(), b"post-compact");
    assert!(reopened.get(&key(25)).is_none());
    assert!(!dir.0.join("blobs.data").exists());
}

#[test]
fn ten_thousand_entry_throughput_and_fast_reopen() {
    const N: u64 = 10_000;
    let dir = TempDir::new("bench10k");
    let sc = scope("bench10k");
    let payload = vec![0x42u8; 256];

    let t_write = Instant::now();
    {
        let store = PackfileStore::open(&dir.0, "shaders", sc).unwrap();
        for i in 0..N {
            store.put(key(i), payload.clone()).unwrap();
        }
        store.flush().unwrap();
        assert_eq!(store.len(), N as usize);
    }
    let write_ms = t_write.elapsed().as_secs_f64() * 1e3;

    let t_open = Instant::now();
    let store = PackfileStore::open(&dir.0, "shaders", sc).unwrap();
    let open_ms = t_open.elapsed().as_secs_f64() * 1e3;
    assert_eq!(store.len(), N as usize);

    let t_read = Instant::now();
    for i in 0..N {
        let got = store.get(&key(i)).unwrap();
        assert_eq!(got.len(), payload.len());
    }
    let read_ms = t_read.elapsed().as_secs_f64() * 1e3;

    eprintln!(
        "packfile 10k bench: write+flush={write_ms:.1} ms, index_open={open_ms:.2} ms, 10k_reads={read_ms:.1} ms"
    );
}

#[test]
fn a_shard_still_being_written_holds_back_every_later_shard_so_they_merge_in_order() {
    let dir = TempDir::new("busy-shard");
    let sc = scope("busy-scope");
    let mut writing = PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "run-1").unwrap();
    writing.append(key(1), b"in-progress").unwrap();
    writing.append(key(2), b"deleted-later").unwrap();
    let mut done = PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "run-2").unwrap();
    done.delete(key(2)).unwrap();
    done.append(key(4), b"finished").unwrap();
    let later = done.finish().unwrap();

    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert!(store.is_read_only());
    assert_eq!(store.open_stats().merged_shards, 0);
    assert_eq!(store.open_stats().busy_shards, 1);
    assert_eq!(store.open_stats().kept_shards, 1);
    assert!(store.is_empty());
    drop(store);
    assert!(later.exists());

    writing.append(key(3), b"appended-after-open").unwrap();
    let path = writing.finish().unwrap();
    assert!(path.exists());
    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(store.open_stats().merged_shards, 2);
    assert_eq!(store.get(&key(1)).unwrap(), b"in-progress");
    assert_eq!(store.get(&key(3)).unwrap(), b"appended-after-open");
    assert_eq!(store.get(&key(4)).unwrap(), b"finished");
    assert!(store.get(&key(2)).is_none());
    assert!(!path.exists() && !later.exists());
}

#[test]
fn a_shard_writer_never_truncates_an_existing_shard() {
    let dir = TempDir::new("no-truncate");
    let sc = scope("tag-scope");
    let mut first = PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "7-1").unwrap();
    first.append(key(1), b"first").unwrap();
    first.finish().unwrap();
    assert!(PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "7-1").is_err());
    assert!(PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "../x").is_err());
    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(store.get(&key(1)).unwrap(), b"first");
}

fn record_offset(i: u64, payload: usize) -> u64 {
    FILE_HEADER_LEN + i * (DATA_RECORD_HEAD + payload) as u64
}

fn each_index_write_follows_a_data_sync(events: &[&str]) -> bool {
    events
        .iter()
        .enumerate()
        .all(|(i, e)| *e != "index-write" || (i > 0 && events[i - 1] == "data-sync"))
}

#[test]
fn a_read_error_in_the_unindexed_data_tail_fails_the_open_and_truncates_nothing() {
    faults::clear();
    let dir = TempDir::new("tail-io");
    let sc = scope("tail-io");
    let index_path = dir.0.join("blobs.index");
    let data_path = dir.0.join("blobs.data");
    {
        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        for i in 0..10u64 {
            store.put(key(i), vec![i as u8; 700]).unwrap();
        }
        store.flush().unwrap();
    }
    let short_index = std::fs::read(&index_path).unwrap();
    {
        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        for i in 10..15u64 {
            store.put(key(i), vec![i as u8; 700]).unwrap();
        }
        store.flush().unwrap();
    }
    std::fs::write(&index_path, &short_index).unwrap();
    let data_before = std::fs::read(&data_path).unwrap();

    faults::fail_reads_covering(Some(data_before.len() as u64), record_offset(10, 700) + 60);
    let failed = PackfileStore::open(&dir.0, "blobs", sc);
    faults::clear();
    assert!(failed.is_err());
    assert_eq!(std::fs::read(&data_path).unwrap(), data_before);

    let recovered = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(recovered.open_stats().truncated_data_bytes, 0);
    assert_eq!(recovered.len(), 15);
    for i in 0..15u64 {
        assert_eq!(recovered.get(&key(i)).unwrap(), vec![i as u8; 700]);
    }
}

#[test]
fn a_torn_data_tail_is_still_truncated_after_a_clean_read() {
    faults::clear();
    let dir = TempDir::new("tail-torn");
    let sc = scope("tail-torn");
    {
        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        store.put(key(1), vec![1u8; 64]).unwrap();
        store.flush().unwrap();
    }
    let data_path = dir.0.join("blobs.data");
    let mut torn = std::fs::read(&data_path).unwrap();
    let good_len = torn.len() as u64;
    torn.extend_from_slice(&encode_data_head(LIVE_RECORD_MAGIC, &key(2), 64, 0));
    torn.extend_from_slice(&[9u8; 10]);
    std::fs::write(&data_path, &torn).unwrap();
    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(
        store.open_stats().truncated_data_bytes,
        torn.len() as u64 - good_len
    );
    assert_eq!(std::fs::metadata(&data_path).unwrap().len(), good_len);
}

#[test]
fn a_newest_generation_that_cannot_be_opened_fails_the_open_and_deletes_no_generation() {
    faults::clear();
    let dir = TempDir::new("gen-share");
    let sc = scope("gen-share");
    {
        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        for i in 0..20u64 {
            store.put(key(i), vec![i as u8; 120]).unwrap();
        }
        store.flush().unwrap();
        assert_eq!(store.compact().unwrap().generation, 1);
        for i in 20..25u64 {
            store.put(key(i), vec![i as u8; 120]).unwrap();
        }
        store.flush().unwrap();
    }
    let generation = generation_dir(&dir.0, "blobs", 1);
    let gen_data = std::fs::read(data_file_path(&generation, "blobs")).unwrap();
    let gen_index = std::fs::read(index_file_path(&generation, "blobs")).unwrap();
    let root_data = std::fs::read(dir.0.join("blobs.data")).unwrap();

    faults::fail_opens_of(&index_file_path(&generation, "blobs"));
    let failed = PackfileStore::open(&dir.0, "blobs", sc);
    faults::clear();
    assert!(failed.is_err());
    assert_eq!(
        std::fs::read(data_file_path(&generation, "blobs")).unwrap(),
        gen_data
    );
    assert_eq!(
        std::fs::read(index_file_path(&generation, "blobs")).unwrap(),
        gen_index
    );
    assert_eq!(std::fs::read(dir.0.join("blobs.data")).unwrap(), root_data);

    let reopened = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(reopened.open_stats().generation, 1);
    assert_eq!(reopened.len(), 25);
    for i in 0..25u64 {
        assert_eq!(reopened.get(&key(i)).unwrap(), vec![i as u8; 120]);
    }
    assert!(!dir.0.join("blobs.data").exists());
}

#[test]
fn compaction_aborts_on_an_unreadable_live_record_and_keeps_the_live_generation() {
    faults::clear();
    let dir = TempDir::new("compact-io");
    let sc = scope("compact-io");
    let unreadable = record_offset(5, 300) + 80;
    let options = PackfileOptions {
        before_batch: Some(WriterHook(Arc::new(move || {
            faults::fail_reads_covering(None, unreadable)
        }))),
        ..PackfileOptions::default()
    };
    let store = PackfileStore::open_with_options(&dir.0, "blobs", sc, options).unwrap();
    for i in 0..10u64 {
        store.put(key(i), vec![i as u8; 300]).unwrap();
    }
    store.flush().unwrap();
    let data_before = std::fs::read(dir.0.join("blobs.data")).unwrap();

    assert!(store.compact().is_err());
    assert!(!generation_dir(&dir.0, "blobs", 1).exists());
    assert_eq!(store.len(), 10);
    for i in 0..10u64 {
        assert_eq!(store.get(&key(i)).unwrap(), vec![i as u8; 300]);
    }
    store.put(key(10), vec![10u8; 300]).unwrap();
    store.flush().unwrap();
    drop(store);
    assert!(
        std::fs::read(dir.0.join("blobs.data"))
            .unwrap()
            .starts_with(&data_before)
    );

    let reopened = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(reopened.open_stats().generation, 0);
    assert_eq!(reopened.len(), 11);
    for i in 0..11u64 {
        assert_eq!(reopened.get(&key(i)).unwrap(), vec![i as u8; 300]);
    }
}

#[test]
fn flush_timeout_reports_a_failed_writer_like_flush() {
    faults::clear();
    let dir = TempDir::new("flush-timeout-failed");
    let sc = scope("flush-timeout-failed");
    let options = PackfileOptions {
        before_batch: Some(WriterHook(Arc::new(faults::fail_writes))),
        ..PackfileOptions::default()
    };
    let store = PackfileStore::open_with_options(&dir.0, "blobs", sc, options).unwrap();
    assert!(!store.write_failed());
    assert!(store.try_put(key(1), Arc::from(vec![1u8; 64]), true));
    assert!(store.flush_timeout(Duration::from_secs(30)).is_err());
    assert!(store.write_failed());
    assert!(store.flush().is_err());
    assert!(store.flush_timeout(Duration::from_secs(30)).is_err());

    let healthy = TempDir::new("flush-timeout-ok");
    let ok = PackfileStore::open(&healthy.0, "blobs", sc).unwrap();
    assert!(ok.try_put(key(1), Arc::from(vec![1u8; 64]), true));
    assert!(ok.flush_timeout(Duration::from_secs(30)).unwrap());
    assert!(!ok.write_failed());
}

#[test]
fn index_entries_reach_the_index_file_only_after_the_data_they_name_is_synced() {
    faults::clear();
    let dir = TempDir::new("ordering");
    let sc = scope("ordering");
    let (mut files, map, _) = open_or_recover(&dir.0, "blobs", sc).unwrap();
    let reader = open_read_handle(&data_file_path(&files.dir, "blobs")).unwrap();
    let active = Active {
        generation: files.generation,
        dir: files.dir.clone(),
        data_reader: Some(Arc::new(reader)),
        index: map,
        data_end: files.data_end,
    };
    let shared = Shared::new(dir.0.clone(), "blobs".into(), sc, 1 << 20, active, false);
    let index_path = dir.0.join("blobs.index");
    let batch = |from: u64| -> Vec<WriteOp> {
        (from..from + 64)
            .map(|i| WriteOp::Put {
                seq: i + 1,
                key: key(i),
                payload: Arc::from(vec![i as u8; 64]),
                replace: true,
            })
            .collect()
    };
    faults::record_events();
    apply_batch(
        &shared,
        &mut files,
        &batch(0),
        &mut Vec::new(),
        &mut Vec::new(),
    );
    assert_eq!(
        std::fs::metadata(&index_path).unwrap().len(),
        FILE_HEADER_LEN
    );
    assert_eq!(faults::take_events(), ["data-write"]);
    files.sync().unwrap();
    assert_eq!(faults::take_events(), ["data-sync", "index-write"]);

    for round in 1..20u64 {
        apply_batch(
            &shared,
            &mut files,
            &batch(round * 64),
            &mut Vec::new(),
            &mut Vec::new(),
        );
    }
    let events = faults::take_events();
    assert!(events.contains(&"index-write"));
    assert!(each_index_write_follows_a_data_sync(&events));
    files.sync().unwrap();
    assert!(each_index_write_follows_a_data_sync(&faults::take_events()));

    let stats = run_compaction(&shared, &mut files).unwrap();
    assert_eq!(stats.live_entries, 20 * 64);
    let events = faults::take_events();
    let first_index_write = events.iter().position(|e| *e == "index-write").unwrap();
    assert!(
        events[..first_index_write]
            .iter()
            .filter(|e| **e == "data-write")
            .count()
            == 20 * 64
    );
    assert_eq!(events[first_index_write - 1], "data-sync");
    assert!(each_index_write_follows_a_data_sync(&events));
    faults::clear();
    drop(files);
    drop(shared);

    let reopened = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(reopened.len(), 20 * 64);
    assert!(!reopened.open_stats().rebuilt_index);
}

#[test]
fn a_shard_read_error_rolls_the_merge_back_and_keeps_the_shard() {
    faults::clear();
    let dir = TempDir::new("shard-io");
    let sc = scope("shard-io");
    let payload = 5 << 20;
    let shard_path = {
        let mut shard = PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "io").unwrap();
        for i in 0..3u64 {
            shard.append(key(i), &vec![i as u8; payload]).unwrap();
        }
        shard.finish().unwrap()
    };
    let shard_bytes = std::fs::read(&shard_path).unwrap();

    faults::fail_reads_covering(
        Some(shard_bytes.len() as u64),
        record_offset(2, payload) + 100,
    );
    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    faults::clear();
    assert!(store.is_read_only());
    assert_eq!(store.open_stats().kept_shards, 1);
    assert_eq!(store.open_stats().merged_shards, 0);
    assert!(store.is_empty());
    assert!(store.get(&key(0)).is_none());
    drop(store);
    assert_eq!(std::fs::read(&shard_path).unwrap(), shard_bytes);
    assert_eq!(
        std::fs::metadata(dir.0.join("blobs.data")).unwrap().len(),
        FILE_HEADER_LEN
    );

    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(store.open_stats().merged_shards, 1);
    for i in 0..3u64 {
        assert_eq!(store.get(&key(i)).unwrap(), vec![i as u8; payload]);
    }
    assert!(!shard_path.exists());
}

#[test]
fn a_shard_read_error_keeps_every_later_shard_so_they_merge_in_order() {
    let payload = 4096;
    for fault_at in [10, record_offset(0, payload) + 100] {
        faults::clear();
        let dir = TempDir::new("shard-order");
        let sc = scope("shard-order");
        let first = {
            let mut shard =
                PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "a").unwrap();
            shard.append(key(7), &vec![7u8; payload]).unwrap();
            shard.finish().unwrap()
        };
        let second = {
            let mut shard =
                PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "b").unwrap();
            shard.delete(key(7)).unwrap();
            shard.finish().unwrap()
        };

        faults::fail_reads_covering(Some(std::fs::metadata(&first).unwrap().len()), fault_at);
        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        faults::clear();
        assert_eq!(store.open_stats().kept_shards, 2, "fault at {fault_at}");
        assert_eq!(store.open_stats().merged_shards, 0, "fault at {fault_at}");
        assert!(store.is_empty());
        drop(store);
        assert!(first.exists() && second.exists());

        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        assert_eq!(store.open_stats().merged_shards, 2);
        assert!(store.get(&key(7)).is_none());
        drop(store);
        assert!(!first.exists() && !second.exists());
        assert!(
            PackfileStore::open(&dir.0, "blobs", sc)
                .unwrap()
                .get(&key(7))
                .is_none()
        );
    }
}

#[test]
fn an_accepted_put_is_still_served_after_the_writer_fails_to_write_it() {
    faults::clear();
    let dir = TempDir::new("failed-write-keeps");
    let sc = scope("failed-write-keeps");
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let held = Arc::clone(&gate);
    let (taken, batch_taken) = std::sync::mpsc::channel();
    let taken = Mutex::new(taken);
    let options = PackfileOptions {
        before_batch: Some(WriterHook(Arc::new(move || {
            let _ = taken.lock().unwrap().send(());
            let (open, turned) = &*held;
            let mut open = open.lock().unwrap();
            while !*open {
                open = turned.wait(open).unwrap();
            }
            faults::fail_writes();
        }))),
        ..PackfileOptions::default()
    };
    let store = PackfileStore::open_with_options(&dir.0, "blobs", sc, options).unwrap();
    let (first, second) = (vec![9u8; 4096], vec![8u8; 2048]);
    assert!(store.put_waiting(
        key(1),
        Arc::from(first.clone()),
        false,
        Duration::ZERO,
        || false
    ));
    batch_taken.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(store.try_put(key(2), Arc::from(second.clone()), false));
    release(&gate);
    assert!(store.flush().is_err());
    let settled = Instant::now();
    while store.shared.pending.lock().unwrap().queued_bytes > 0 {
        assert!(settled.elapsed() < Duration::from_secs(5));
        thread::sleep(Duration::from_millis(1));
    }

    assert!(store.write_failed());
    assert_eq!(store.get(&key(1)).unwrap(), first);
    assert_eq!(store.get(&key(2)).unwrap(), second);
    assert!(!store.try_put(key(3), Arc::from(vec![3u8; 64]), true));
    assert!(store.get(&key(3)).is_none());
    drop(store);
    let reopened = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert!(reopened.get(&key(1)).is_none() && reopened.get(&key(2)).is_none());
}

fn drained(store: &PackfileStore) {
    let began = Instant::now();
    loop {
        {
            let pending = store.shared.pending.lock().unwrap();
            if pending.queued_bytes == 0 && pending.queue.is_empty() {
                return;
            }
        }
        assert!(began.elapsed() < Duration::from_secs(5));
        thread::sleep(Duration::from_millis(1));
    }
}

fn failing_writer(
    armed: &Arc<AtomicBool>,
    gate: &Arc<(Mutex<bool>, Condvar)>,
) -> (PackfileOptions, std::sync::mpsc::Receiver<()>) {
    let (armed, held) = (Arc::clone(armed), Arc::clone(gate));
    let (taken, batch_taken) = std::sync::mpsc::channel();
    let taken = Mutex::new(taken);
    let options = PackfileOptions {
        before_batch: Some(WriterHook(Arc::new(move || {
            if !armed.load(Ordering::SeqCst) {
                return;
            }
            let _ = taken.lock().unwrap().send(());
            let (open, turned) = &*held;
            let mut open = open.lock().unwrap();
            while !*open {
                open = turned.wait(open).unwrap();
            }
            faults::fail_writes();
        }))),
        ..PackfileOptions::default()
    };
    (options, batch_taken)
}

#[test]
fn a_put_queued_behind_a_failed_delete_of_its_key_is_served_once_the_writer_drains() {
    faults::clear();
    let dir = TempDir::new("failed-delete-put");
    let sc = scope("failed-delete-put");
    let armed = Arc::new(AtomicBool::new(false));
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let (options, batch_taken) = failing_writer(&armed, &gate);
    let store = PackfileStore::open_with_options(&dir.0, "blobs", sc, options).unwrap();
    let (old, new) = (vec![1u8; 512], vec![2u8; 768]);
    store.put(key(5), old.clone()).unwrap();
    store.flush().unwrap();
    assert_eq!(store.len(), 1);

    armed.store(true, Ordering::SeqCst);
    store.delete(key(5));
    batch_taken.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(store.get(&key(5)).is_none());
    assert!(store.try_put(key(5), Arc::from(new.clone()), false));
    release(&gate);
    drained(&store);

    assert!(store.write_failed());
    assert_eq!(store.len(), 1);
    assert_eq!(store.get(&key(5)).unwrap(), new);
    assert!(store.contains(&key(5)));
}

#[test]
fn a_delete_after_the_writer_failed_hides_a_served_key_without_growing_pending() {
    faults::clear();
    let dir = TempDir::new("failed-delete-bound");
    let sc = scope("failed-delete-bound");
    let armed = Arc::new(AtomicBool::new(false));
    let gate = Arc::new((Mutex::new(true), Condvar::new()));
    let (options, _batch_taken) = failing_writer(&armed, &gate);
    let store = PackfileStore::open_with_options(&dir.0, "blobs", sc, options).unwrap();
    store.put(key(1), vec![1u8; 64]).unwrap();
    store.flush().unwrap();
    armed.store(true, Ordering::SeqCst);
    assert!(store.try_put(key(2), Arc::from(vec![2u8; 64]), true));
    assert!(store.flush().is_err());
    drained(&store);
    assert!(store.write_failed());
    let sizes = |store: &PackfileStore| {
        let pending = store.shared.pending.lock().unwrap();
        (pending.entries.len(), pending.queue.len())
    };
    let (entries, queued) = sizes(&store);
    assert_eq!((entries, queued), (1, 0));

    for i in 100..1100 {
        store.delete(key(i));
    }
    assert_eq!(sizes(&store), (entries, queued));

    store.delete(key(1));
    store.delete(key(1));
    store.delete(key(2));
    assert!(store.get(&key(1)).is_none() && store.get(&key(2)).is_none());
    assert!(!store.contains(&key(1)) && !store.contains(&key(2)));
    assert_eq!(sizes(&store), (entries + 1, queued));
    drained(&store);
    assert_eq!(sizes(&store), (entries + 1, queued));
}

#[test]
fn a_shard_listing_error_merges_no_shard() {
    faults::clear();
    let dir = TempDir::new("shard-listing");
    let sc = scope("shard-listing");
    let first = {
        let mut shard = PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "a").unwrap();
        shard.append(key(7), b"put-in-a").unwrap();
        shard.finish().unwrap()
    };
    let second = {
        let mut shard = PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "b").unwrap();
        shard.delete(key(7)).unwrap();
        shard.append(key(8), b"put-in-b").unwrap();
        shard.finish().unwrap()
    };

    faults::fail_listing_of(&first);
    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    faults::clear();
    assert!(store.is_read_only());
    assert_eq!(store.open_stats().merged_shards, 0);
    assert!(store.open_stats().kept_shards >= 1);
    assert!(store.is_empty());
    drop(store);
    assert!(first.exists() && second.exists());

    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(store.open_stats().merged_shards, 2);
    assert!(store.get(&key(7)).is_none());
    assert_eq!(store.get(&key(8)).unwrap(), b"put-in-b");
    drop(store);
    assert!(!first.exists() && !second.exists());
}

#[test]
fn a_merged_shard_that_cannot_be_removed_holds_back_every_later_shard() {
    faults::clear();
    let dir = TempDir::new("shard-unlink");
    let sc = scope("shard-unlink");
    let first = {
        let mut shard = PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "a").unwrap();
        shard.append(key(7), b"put-in-a").unwrap();
        shard.finish().unwrap()
    };
    let second = {
        let mut shard = PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "b").unwrap();
        shard.delete(key(7)).unwrap();
        shard.finish().unwrap()
    };

    faults::fail_removes_of(&first);
    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    faults::clear();
    assert_eq!(store.open_stats().merged_shards, 0);
    assert_eq!(store.open_stats().kept_shards, 2);
    assert!(store.get(&key(7)).is_none());
    drop(store);
    assert!(first.exists() && second.exists());

    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(store.open_stats().merged_shards, 2);
    assert!(store.get(&key(7)).is_none());
    drop(store);
    assert!(!first.exists() && !second.exists());
    assert!(
        PackfileStore::open(&dir.0, "blobs", sc)
            .unwrap()
            .get(&key(7))
            .is_none()
    );
}

#[test]
fn a_shard_that_cannot_be_removed_is_not_applied_and_its_store_writes_nothing() {
    faults::clear();
    let dir = TempDir::new("shard-unlink-ro");
    let sc = scope("shard-unlink-ro");
    let shard = {
        let mut shard = PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "a").unwrap();
        shard.append(key(7), b"put-in-a").unwrap();
        shard.finish().unwrap()
    };
    let data = data_file_path(&dir.0, "blobs");
    let index = index_file_path(&dir.0, "blobs");

    faults::fail_removes_of(&shard);
    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    faults::clear();
    assert!(store.is_read_only());
    assert!(store.open_stats().unlink_failed);
    assert_eq!(store.open_stats().kept_shards, 1);
    assert_eq!(store.open_stats().merged_shards, 0);
    assert!(store.get(&key(7)).is_none());
    let lens = (
        std::fs::metadata(&data).unwrap().len(),
        std::fs::metadata(&index).unwrap().len(),
    );
    assert_eq!(lens.0, FILE_HEADER_LEN);
    store.delete(key(7));
    assert!(store.put(key(8), b"after".to_vec()).is_err());
    store.flush().unwrap();
    drop(store);
    assert_eq!(
        (
            std::fs::metadata(&data).unwrap().len(),
            std::fs::metadata(&index).unwrap().len()
        ),
        lens
    );
    assert!(shard.exists());

    faults::fail_listing_of(&shard);
    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    faults::clear();
    assert!(store.is_read_only());
    assert!(store.get(&key(7)).is_none());
    store.delete(key(7));
    store.flush().unwrap();
    drop(store);
    assert_eq!(
        (
            std::fs::metadata(&data).unwrap().len(),
            std::fs::metadata(&index).unwrap().len()
        ),
        lens
    );

    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert!(!store.is_read_only());
    assert!(!store.open_stats().unlink_failed);
    assert_eq!(store.open_stats().merged_shards, 1);
    assert!(!shard.exists());
    assert_eq!(store.get(&key(7)).unwrap(), b"put-in-a");
    store.delete(key(7));
    store.flush().unwrap();
    drop(store);
    for _ in 0..2 {
        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        assert!(!store.is_read_only());
        assert!(store.get(&key(7)).is_none());
    }
}

#[test]
fn a_shard_left_unmerged_on_open_keeps_a_later_delete_from_being_undone() {
    enum Held {
        Unreadable,
        Unlisted,
        Busy,
    }
    for held in [Held::Unreadable, Held::Unlisted, Held::Busy] {
        faults::clear();
        let dir = TempDir::new("shard-unmerged-delete");
        let sc = scope("shard-unmerged-delete");
        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        store.put(key(7), b"in-base".to_vec()).unwrap();
        store.flush().unwrap();
        drop(store);
        let shard = {
            let mut shard =
                PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "a").unwrap();
            shard.append(key(7), b"put-in-shard-a").unwrap();
            shard.finish().unwrap()
        };
        let data = data_file_path(&dir.0, "blobs");
        let index = index_file_path(&dir.0, "blobs");
        let shard_len = std::fs::metadata(&shard).unwrap().len();
        assert_ne!(shard_len, std::fs::metadata(&data).unwrap().len());
        assert_ne!(shard_len, std::fs::metadata(&index).unwrap().len());
        let lens = (
            std::fs::metadata(&data).unwrap().len(),
            std::fs::metadata(&index).unwrap().len(),
        );

        let holder = match held {
            Held::Unreadable => {
                faults::fail_reads_covering(Some(shard_len), 10);
                None
            }
            Held::Unlisted => {
                faults::fail_listing_of(&shard);
                None
            }
            Held::Busy => {
                let file = std::fs::File::open(&shard).unwrap();
                file.try_lock().unwrap();
                Some(file)
            }
        };
        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        faults::clear();
        assert!(store.is_read_only());
        assert!(store.open_stats().kept_shards + store.open_stats().busy_shards >= 1);
        assert_eq!(store.open_stats().merged_shards, 0);
        assert_eq!(store.get(&key(7)).unwrap(), b"in-base");
        store.delete(key(7));
        store.flush().unwrap();
        drop(store);
        drop(holder);
        assert_eq!(
            (
                std::fs::metadata(&data).unwrap().len(),
                std::fs::metadata(&index).unwrap().len()
            ),
            lens
        );
        assert!(shard.exists());

        let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
        assert!(!store.is_read_only());
        assert_eq!(store.open_stats().merged_shards, 1);
        assert!(!shard.exists());
        assert_eq!(store.get(&key(7)).unwrap(), b"put-in-shard-a");
        store.delete(key(7));
        store.flush().unwrap();
        drop(store);
        for _ in 0..2 {
            let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
            assert!(!store.is_read_only());
            assert!(store.get(&key(7)).is_none());
        }
    }
}

#[test]
fn a_shard_is_published_only_once_its_header_is_written_and_locked() {
    faults::clear();
    let dir = TempDir::new("shard-publish");
    let sc = scope("shard-publish");
    let seen = std::rc::Rc::new(std::cell::RefCell::new(None));
    let (look, root) = (std::rc::Rc::clone(&seen), dir.0.clone());
    faults::on_shard_unpublished(move |creating| {
        let visible: Vec<String> = std::fs::read_dir(&root)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("blobs.shard-"))
            .collect();
        let stats = PackfileStore::open(&root, "blobs", sc)
            .unwrap()
            .open_stats()
            .clone();
        *look.borrow_mut() = Some((creating.exists(), visible, stats));
    });
    let mut shard = PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "a").unwrap();
    let (existed, visible, stats) = seen
        .borrow_mut()
        .take()
        .expect("the shard was looked at before it was published");
    assert!(existed);
    assert!(visible.is_empty(), "{visible:?}");
    assert_eq!(
        (stats.merged_shards, stats.busy_shards, stats.kept_shards),
        (0, 0, 0)
    );

    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(
        (
            store.open_stats().merged_shards,
            store.open_stats().busy_shards
        ),
        (0, 1)
    );
    drop(store);
    assert!(shard.path().exists());
    shard.append(key(1), b"published").unwrap();
    shard.finish().unwrap();
    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(store.open_stats().merged_shards, 1);
    assert_eq!(store.get(&key(1)).unwrap(), b"published");
    let names: Vec<String> = std::fs::read_dir(&dir.0)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains("shard-"))
        .collect();
    assert!(names.is_empty(), "{names:?}");
}

#[test]
fn a_transient_read_error_keeps_the_entry_through_a_later_compaction() {
    faults::clear();
    let dir = TempDir::new("transient-read");
    let sc = scope("transient-read");
    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    for i in 0..4u64 {
        store.put(key(i), vec![i as u8; 300]).unwrap();
    }
    store.flush().unwrap();

    faults::fail_reads_covering(None, record_offset(2, 300) + 80);
    assert_eq!(store.get_checked(&key(2)), ReadOutcome::Miss);
    faults::clear();
    assert_eq!(store.corrupt_reads(), 0);
    assert_eq!(store.len(), 4);
    store.compact().unwrap();
    assert_eq!(store.get(&key(2)).unwrap(), vec![2u8; 300]);
    drop(store);

    let reopened = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert_eq!(reopened.open_stats().generation, 1);
    assert_eq!(reopened.len(), 4);
    for i in 0..4u64 {
        assert_eq!(reopened.get(&key(i)).unwrap(), vec![i as u8; 300]);
    }
}

fn patterned(len: usize, salt: u8) -> Vec<u8> {
    (0..len).map(|i| (i % 251) as u8 ^ salt).collect()
}

#[test]
fn a_shard_record_larger_than_one_merge_chunk_streams_with_bounded_buffers_and_checks_its_crc()
{
    faults::clear();
    let big = MERGE_CHUNK_BYTES + (3 << 20) + 17;
    let dir = TempDir::new("stream-merge");
    let sc = scope("stream-merge");
    {
        let mut shard = PackfileShardWriter::create_tagged(&dir.0, "blobs", sc, "big").unwrap();
        shard.append(key(0), &patterned(100, 1)).unwrap();
        shard.append(key(1), &patterned(big, 2)).unwrap();
        shard.append(key(2), &patterned(200, 3)).unwrap();
        shard.finish().unwrap();
    }
    faults::record_events();
    let store = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert!(each_index_write_follows_a_data_sync(&faults::take_events()));
    assert!(faults::merge_peak() <= MERGE_CHUNK_BYTES + STREAM_CHUNK_BYTES);
    assert_eq!(store.open_stats().merged_shard_records, 3);
    assert_eq!(store.get(&key(0)).unwrap(), patterned(100, 1));
    assert_eq!(store.get(&key(1)).unwrap(), patterned(big, 2));
    assert_eq!(store.get(&key(2)).unwrap(), patterned(200, 3));
    drop(store);
    let reopened = PackfileStore::open(&dir.0, "blobs", sc).unwrap();
    assert!(!reopened.open_stats().rebuilt_index);
    assert_eq!(reopened.get(&key(1)).unwrap(), patterned(big, 2));
    drop(reopened);
    faults::clear();

    let bad = TempDir::new("stream-merge-crc");
    let shard_path = {
        let mut shard = PackfileShardWriter::create_tagged(&bad.0, "blobs", sc, "bad").unwrap();
        shard.append(key(0), &patterned(100, 1)).unwrap();
        shard.append(key(1), &patterned(big, 2)).unwrap();
        shard.append(key(2), &patterned(200, 3)).unwrap();
        shard.finish().unwrap()
    };
    let mut bytes = std::fs::read(&shard_path).unwrap();
    let flip = (FILE_HEADER_LEN as usize + DATA_RECORD_HEAD + 100) + DATA_RECORD_HEAD + big / 2;
    bytes[flip] ^= 0x40;
    std::fs::write(&shard_path, &bytes).unwrap();
    let store = PackfileStore::open(&bad.0, "blobs", sc).unwrap();
    assert!(faults::merge_peak() <= MERGE_CHUNK_BYTES + STREAM_CHUNK_BYTES);
    assert_eq!(store.open_stats().merged_shard_records, 1);
    assert_eq!(store.get(&key(0)).unwrap(), patterned(100, 1));
    assert!(store.get(&key(1)).is_none());
    assert!(store.get(&key(2)).is_none());
    drop(store);
    let data_len = std::fs::metadata(bad.0.join("blobs.data")).unwrap().len();
    assert_eq!(data_len, FILE_HEADER_LEN + (DATA_RECORD_HEAD + 100) as u64);
    let reopened = PackfileStore::open(&bad.0, "blobs", sc).unwrap();
    assert!(reopened.get(&key(1)).is_none());
    assert_eq!(reopened.open_stats().truncated_data_bytes, 0);
}
