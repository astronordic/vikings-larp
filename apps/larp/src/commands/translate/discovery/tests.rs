use super::super::sources;
use super::*;
use std::io::Cursor;

fn scan(
    input: &mut (impl Read + Seek),
    len: usize,
    mut emit: impl FnMut(Cow<'_, [u8]>),
) -> io::Result<()> {
    super::scan(input, len, |bytes| {
        emit(bytes);
        true
    })
}

// Raw deflate containing the same empty DXBC as the small-file scan fixture.
const PACKED: &[u8] = b"\x00\x32\x17\0\0\0\xe7\xdc\x0d\0\x17\0\0\0\x20\0\0\0\x73\x89\x70\x72\x66\xc0\x02\x14\xa0\x34\x00";

fn raw(id: u8, size: usize) -> Vec<u8> {
    let mut data = vec![0; size];
    data[..4].copy_from_slice(b"DXBC");
    data[4] = id;
    data[24..28].copy_from_slice(&(size as u32).to_le_bytes());
    data
}

fn compare(data: &[u8]) -> Vec<Vec<u8>> {
    let expected: Vec<_> = sources(data)
        .into_iter()
        .filter_map(|source| source.bytes().map(Cow::into_owned))
        .collect();
    let mut got = Vec::new();
    scan(&mut Cursor::new(data), data.len(), |s| {
        got.push(s.into_owned())
    })
    .unwrap();
    assert_eq!(got, expected);
    got
}

#[test]
fn packed_records_precede_raw_and_can_stop_both_scan_paths() -> io::Result<()> {
    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let path = std::env::temp_dir().join(format!("vodka-mixed-{}-{nonce}", std::process::id()));
    for padding in [0, BLOCK] {
        let mut data = raw(1, 32);
        data.extend_from_slice(PACKED);
        data.extend_from_slice(PACKED);
        data.resize(data.len() + padding, 0);
        data.extend_from_slice(b"SGD5");
        std::fs::write(&path, data)?;
        let mut ids = Vec::new();
        visit(&path, |bytes| {
            ids.push(bytes[4]);
            false
        })?;
        assert_eq!(ids, [0]);
        ids.clear();
        visit(&path, |bytes| {
            ids.push(bytes[4]);
            true
        })?;
        std::fs::remove_file(&path)?;
        assert_eq!(ids, [0, 0, 1]);
    }
    Ok(())
}

#[test]
fn split_headers_and_late_archive_magic_keep_packed_then_raw_order() {
    for offset in [
        BLOCK - 31,
        BLOCK - 3,
        BLOCK - 1,
        BLOCK,
        BLOCK + 1,
        BLOCK + 5,
    ] {
        let mut data = vec![0; 3 * BLOCK + 2];
        data[..32].copy_from_slice(&raw(1, 32));
        data[offset..offset + 32].copy_from_slice(&raw(2, 32));
        let start = BLOCK + offset - BEFORE;
        data[start..start + PACKED.len()].copy_from_slice(PACKED);
        data[3 * BLOCK - 2..].copy_from_slice(b"SGD5");
        let got = compare(&data);
        assert_eq!(got, [raw(0, 32), raw(1, 32), raw(2, 32)]);
        data[3 * BLOCK - 2] = 0;
        assert_eq!(compare(&data).len(), 2);
    }
}

#[test]
fn nested_and_repeated_raw_containers_are_emitted_once_per_offset() {
    let mut data = raw(1, 2 * BLOCK + 32);
    for at in [BLOCK - 1, BLOCK + 31, 2 * BLOCK] {
        data[at..at + 32].copy_from_slice(&raw(2, 32));
    }
    assert_eq!(compare(&data).len(), 4);
}

#[test]
fn invalid_lengths_corrupt_bodies_and_incomplete_tails_do_not_hide_valid_records() {
    let mut data = vec![0; BLOCK + 512];
    data[..4].copy_from_slice(b"SGD5");
    data[16..48].copy_from_slice(&raw(1, 32));
    data[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
    data[64..96].copy_from_slice(&raw(2, 32));
    data[92..96].copy_from_slice(&1u32.to_le_bytes());
    data[128..128 + PACKED.len()].copy_from_slice(PACKED);
    data[146] = 0xff;
    data[BLOCK..BLOCK + 32].copy_from_slice(&raw(3, 32));
    data.extend_from_slice(&PACKED[..PACKED.len() - 1]);
    assert_eq!(compare(&data), [raw(3, 32)]);
    data.extend_from_slice(b"DXBC");
    compare(&data);
}

#[test]
fn dense_input_handles_short_reads_without_requesting_the_whole_file() {
    struct ShortReads(Cursor<Vec<u8>>);
    impl Read for ShortReads {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            assert!(buf.len() <= BLOCK + BEFORE + AFTER);
            let len = buf.len().min(8191);
            self.0.read(&mut buf[..len])
        }
    }
    impl Seek for ShortReads {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            self.0.seek(pos)
        }
    }

    let data = raw(7, 16384).repeat(192);
    let len = data.len();
    let mut input = ShortReads(Cursor::new(data));
    let mut count = 0;
    scan(&mut input, len, |s| {
        assert_eq!(s.len(), 16384);
        count += 1;
    })
    .unwrap();
    assert_eq!(count, 192);
}

#[test]
fn invalid_part_count_does_not_force_a_whole_file_reread() {
    let mut data = vec![0; 3 * BLOCK];
    data[..4].copy_from_slice(b"DXBC");
    data[24..28].copy_from_slice(&(3 * BLOCK as u32).to_le_bytes());
    data[BLOCK..BLOCK + 32].copy_from_slice(&raw(1, 32));
    data[2 * BLOCK..2 * BLOCK + 32].copy_from_slice(&raw(2, 32));
    // 257 offsets fit in the declared body but exceed the parser's limit.
    for count in [257u32, u32::MAX] {
        data[28..32].copy_from_slice(&count.to_le_bytes());
        assert!(Container::parse(&data).is_err());
        let mut input = Cursor::new(&data);
        let mut ids = Vec::new();
        scan(&mut input, data.len(), |bytes| ids.push(bytes[4])).unwrap();
        assert_eq!(ids, [1, 2]);
        assert_eq!(input.position(), (2 * BLOCK + 32) as u64);
    }
}

#[test]
fn only_media_text_and_debug_files_are_passed_over() {
    for skipped in ["a.bik", "b.WEM", "c.bnk", "d.mp4", "e.dds", "f.png", "g.jpg", "h.json", "i.txt", "j.ini", "k.pdb", "l.Log"] {
        assert!(never_holds_shaders(Path::new(skipped)), "{skipped}");
    }
    for read in ["game.exe", "x64a.rpf", "data.pak", "archive", "update/update.rpf", "lib.dll", "shaders.bin", "a.bik.rpf"] {
        assert!(!never_holds_shaders(Path::new(read)), "{read}");
    }
    assert_eq!((readers(1), readers(8), readers(12), readers(64)), (2, 2, 3, 4));
}

/// Temporary files, removed when dropped.
struct Files(PathBuf, Vec<PathBuf>);

impl Files {
    fn new(label: &str, contents: &[Vec<u8>]) -> Self {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("vodka-{label}-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let paths = contents
            .iter()
            .enumerate()
            .map(|(i, data)| {
                let path = dir.join(format!("{i:03}"));
                std::fs::write(&path, data).unwrap();
                path
            })
            .collect();
        Files(dir, paths)
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// What `read_ordered` gives with `readers`, deduplicated as the scan
/// does: (file, container id) in order, and the ends per file.
fn ordered(files: &Files, readers: usize) -> (Vec<(usize, Vec<u8>)>, Vec<usize>) {
    let seen = std::sync::RwLock::new(std::collections::HashSet::new());
    let known = |hash: &blake3::Hash| seen.read().unwrap().contains(hash);
    let (mut got, mut ends) = (Vec::new(), Vec::new());
    read_ordered(files.1.iter().cloned(), readers, &known, |index, path, found| {
        assert_eq!(path, files.1[index]);
        match found {
            Found::Container(bytes, hash) => {
                assert_eq!(hash, blake3::hash(&bytes));
                if seen.write().unwrap().insert(hash) {
                    got.push((index, bytes));
                }
            }
            Found::End(read) => {
                read.unwrap();
                ends.push(index);
            }
        }
        true
    })
    .unwrap();
    (got, ends)
}

#[test]
fn parallel_readers_keep_the_single_reader_order_and_dedup() {
    // Many files of varied sizes (a windowed one too), with containers
    // repeated within and across files.
    let contents: Vec<Vec<u8>> = (0..40u8)
        .map(|i| {
            let mut data = Vec::new();
            for j in 0..(i % 7) {
                data.extend(raw(i.wrapping_mul(3).wrapping_add(j) % 23, 32 + usize::from(j) * 4));
                data.extend(raw(j, 32));
            }
            if i == 17 {
                data.resize(WHOLE + 3 * BLOCK, 0);
                data.extend(raw(200, 64));
            }
            data
        })
        .collect();
    let files = Files::new("ordered", &contents);
    let serial = ordered(&files, 1);
    // What one plain pass over the files finds, in order.
    let mut expected = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (index, path) in files.1.iter().enumerate() {
        visit(path, |bytes| {
            if seen.insert(blake3::hash(&bytes)) {
                expected.push((index, bytes.into_owned()));
            }
            true
        })
        .unwrap();
    }
    assert_eq!(serial.0, expected);
    assert_eq!(serial.1, (0..40).collect::<Vec<_>>());
    assert!(serial.0.iter().any(|(_, bytes)| bytes[4] == 200));
    for readers in [2, 3, 4, 8] {
        for _ in 0..4 {
            assert_eq!(ordered(&files, readers), serial, "{readers} readers");
        }
    }
}

#[test]
fn a_consumer_can_stop_parallel_readers_mid_file() {
    let contents: Vec<Vec<u8>> = (0..12u8).map(|i| (0..200u8).flat_map(|j| raw(j ^ i, 32)).collect()).collect();
    let files = Files::new("stop", &contents);
    let known = |_: &blake3::Hash| false;
    for stop_after in [1, 150, 450] {
        let mut taken = 0;
        read_ordered(files.1.iter().cloned(), 4, &known, |_, _, found| {
            if matches!(found, Found::Container(..)) {
                taken += 1;
            }
            taken < stop_after
        })
        .unwrap();
        assert_eq!(taken, stop_after);
    }
    // Nothing to read.
    read_ordered(std::iter::empty(), 4, &known, |_, _, _| unreachable!()).unwrap();
}

#[test]
fn a_missing_file_ends_with_its_error_and_the_rest_are_read() {
    let files = Files::new("missing", &[raw(1, 32), raw(2, 32)]);
    let mut paths = files.1.clone();
    paths.insert(1, files.0.join("gone"));
    let known = |_: &blake3::Hash| false;
    let mut seen = Vec::new();
    read_ordered(paths.into_iter(), 2, &known, |index, _, found| {
        seen.push(match found {
            Found::Container(bytes, _) => (index, Some(bytes[4]), true),
            Found::End(read) => (index, None, read.is_ok()),
        });
        true
    })
    .unwrap();
    assert_eq!(seen, [(0, Some(1), true), (0, None, true), (1, None, false), (2, Some(2), true), (2, None, true)]);
}

#[test]
fn a_file_read_whole_finds_what_the_windowed_scan_finds() -> io::Result<()> {
    for padding in [BLOCK, 3 * BLOCK] {
        let mut data = raw(1, 32);
        data.extend_from_slice(PACKED);
        data.resize(padding, 0);
        data.extend(raw(2, 48));
        data.extend_from_slice(PACKED);
        data.extend(b"SGD5");
        assert!(data.len() > BLOCK && data.len() <= WHOLE);
        let files = Files::new("whole", std::slice::from_ref(&data));
        let mut whole = Vec::new();
        visit(&files.1[0], |bytes| {
            whole.push(bytes.into_owned());
            true
        })?;
        assert_eq!(whole, compare(&data));
    }
    Ok(())
}

#[test]
fn failed_buffer_growth_is_reported_as_out_of_memory() {
    let err = reserve(&mut Vec::new(), usize::MAX).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::OutOfMemory);
}

#[test]
fn truncation_on_either_pass_preserves_complete_records() {
    struct Shrinking(Cursor<Vec<u8>>);
    impl Read for Shrinking {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.0.read(buf)
        }
    }
    impl Seek for Shrinking {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            self.0.get_mut().truncate(BLOCK + 63);
            self.0.seek(pos)
        }
    }

    let mut data = vec![0; BLOCK];
    data.extend(raw(1, 32));
    data.extend(raw(2, 32));
    let mut prefix = Cursor::new(&data[..data.len() - 1]);
    let mut first = Vec::new();
    scan(&mut prefix, data.len(), |s| first.push(s.into_owned())).unwrap();
    assert_eq!(first, [raw(1, 32)]);
    let len = data.len();
    let mut second = Vec::new();
    scan(&mut Shrinking(Cursor::new(data)), len, |s| {
        second.push(s.into_owned())
    })
    .unwrap();
    assert_eq!(second, first);
}
