use super::*;
use std::cell::Cell;

/// A recorded list: a copy is (destination, upload, offset, length), the
/// end of a drain's writes to a destination (destination, `DONE`, 0, 0).
type List = Vec<(usize, usize, u64, u64)>;
const DONE: usize = usize::MAX;

fn drain(
    prelude: &mut UploadPrelude<List>,
    opens: &Cell<usize>,
    (kind, class): (PreludeList, CopyClass),
    spans: &[(usize, u64, u64)],
) {
    prelude.record_with(
        kind,
        spans.len(),
        |i| copy_stream::Upload { to: spans[i].0, from: 100 + i, at: spans[i].1, offset: 0, len: spans[i].2, class: 0 },
        || {
            opens.set(opens.get() + 1);
            Vec::new()
        },
        |list, i, at, _, len| {
            list.push((spans[i].0, i, at, len));
            class
        },
        |list, written| list.extend(written.iter().map(|&i| (spans[i].0, DONE, 0, 0))),
    );
}

#[test]
fn it_is_asked_for() {
    for value in [None, Some(""), Some("0"), Some("off"), Some("no"), Some("2"), Some("all1")] {
        assert!(!asked(value), "{value:?}");
    }
    for value in ["1", " 1 ", "on", "ON", "true", "yes", "all"] {
        assert!(asked(Some(value)), "{value}");
    }
}

#[test]
fn a_bulk_drain_keeps_the_copy_queue_unless_older_uploads_are_unsent() {
    for bytes in [0, 1, 4096, BULK_BYTES - 1] {
        assert!(leads(false, bytes) && leads(true, bytes), "{bytes}");
    }
    for bytes in [BULK_BYTES, u64::MAX] {
        assert!(!leads(false, bytes), "{bytes}");
        // The copy queue would run it ahead of older bytes it may write.
        assert!(leads(true, bytes), "{bytes}");
    }
}

#[test]
fn memory_of_one_state_and_tiles_mapped_after_copies_are_not_taken() {
    for after in [false, true] {
        for heap in [D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_HEAP_TYPE_CUSTOM] {
            assert!(takes(Some(heap), after), "{heap:?}");
        }
        for heap in [D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_TYPE_READBACK] {
            assert!(!takes(Some(heap), after), "{heap:?}");
        }
        assert_eq!(takes(None, after), !after);
    }
}

#[test]
fn drains_share_a_list_until_one_meets_earlier_bytes() {
    let mut prelude = UploadPrelude::default();
    let opens = Cell::new(0);
    let [heap, object, taken] =
        [CopyClass::Heap, CopyClass::Object, CopyClass::Taken].map(|class| (PreludeList::Uploads, class));
    drain(&mut prelude, &opens, heap, &[]);
    drain(&mut prelude, &opens, heap, &[(1, 0, 0)]);
    assert!(!prelude.holds());
    assert_eq!(opens.get(), 0);
    drain(&mut prelude, &opens, heap, &[(1, 0, 16), (1, 32, 16)]);
    drain(&mut prelude, &opens, object, &[(2, 0, 8)]);
    // Touching what was written is not meeting it.
    drain(&mut prelude, &opens, heap, &[(1, 16, 8)]);
    assert_eq!(opens.get(), 1);
    assert!(prelude.holds());
    // These bytes were written by the first drain: the next list.
    drain(&mut prelude, &opens, heap, &[(1, 40, 4)]);
    assert_eq!(opens.get(), 2);
    // What the first list wrote no longer counts against the second.
    drain(&mut prelude, &opens, taken, &[(1, 0, 4)]);
    assert_eq!(opens.get(), 2);
    let (lists, counts) = prelude.take();
    assert_eq!(lists, [
        vec![(1, 0, 0, 16), (1, 1, 32, 16), (1, DONE, 0, 0), (2, 0, 0, 8), (2, DONE, 0, 0), (1, 0, 16, 8), (1, DONE, 0, 0)],
        vec![(1, 0, 40, 4), (1, DONE, 0, 0), (1, 0, 0, 4), (1, DONE, 0, 0)],
    ]);
    assert_eq!(counts, [4, 44, 1, 8, 1, 4, 0, 0]);
    assert!(!prelude.holds());
    assert_eq!(prelude.take(), (Vec::new(), [0; 8]));
}

#[test]
fn a_drain_returns_each_destination_it_wrote_once_behind_its_copies() {
    let mut prelude = UploadPrelude::default();
    // Out of order, one destination twice over the same bytes (the last
    // upload wins), and an upload of nothing to a destination of its own.
    let spans = [(5, 0, 4), (6, 0, 4), (5, 8, 4), (5, 0, 4), (7, 0, 0)];
    drain(&mut prelude, &Cell::new(0), (PreludeList::Uploads, CopyClass::Object), &spans);
    let (lists, counts) = prelude.take();
    let [list] = lists.try_into().unwrap();
    let (mut copies, ends): (List, List) = list.iter().partition(|entry| entry.1 != DONE);
    copies.sort_unstable();
    assert_eq!(copies, [(5, 2, 8, 4), (5, 3, 0, 4), (6, 1, 0, 4)]);
    assert_eq!(ends, [(5, DONE, 0, 0), (6, DONE, 0, 0)]);
    assert!(list[..3].iter().all(|entry| entry.1 != DONE));
    assert_eq!(counts, [0, 0, 3, 12, 0, 0, 0, 0]);
}

#[test]
fn pieces_get_lists_of_their_own_in_the_order_they_were_taken() {
    let mut prelude = UploadPrelude::default();
    let opens = Cell::new(0);
    let (uploads, pieces) =
        ((PreludeList::Uploads, CopyClass::Object), (PreludeList::Pieces, CopyClass::Pieces));
    drain(&mut prelude, &opens, uploads, &[(1, 0, 8)]);
    drain(&mut prelude, &opens, pieces, &[(50, 0, 8)]);
    drain(&mut prelude, &opens, pieces, &[(50, 8, 8), (51, 0, 8)]);
    drain(&mut prelude, &opens, pieces, &[(51, 4, 8)]);
    drain(&mut prelude, &opens, uploads, &[(2, 0, 8)]);
    drain(&mut prelude, &opens, uploads, &[(3, 0, 8)]);
    let (lists, counts) = prelude.take();
    let to = |list: &List| list.iter().filter(|e| e.1 != DONE).map(|e| e.0).collect::<Vec<_>>();
    assert_eq!(lists.iter().map(to).collect::<Vec<_>>(), [vec![1], vec![50, 50, 51], vec![51], vec![2, 3]]);
    assert_eq!(counts, [0, 0, 3, 24, 0, 0, 4, 32]);
}

#[test]
fn the_copy_queue_waits_once_for_an_unfinished_upload_mark() {
    let mark = UploadMark::new();
    let mut waits = Vec::new();
    mark.wait(|| panic!("no uploads were sent"), |v| waits.push(v));
    mark.sent(7);
    mark.wait(|| 6, |v| waits.push(v));
    mark.wait(|| panic!("already behind it"), |v| waits.push(v));
    // An older mark does not move it back.
    mark.sent(5);
    mark.wait(|| panic!("already behind it"), |v| waits.push(v));
    // One the graphics queue has reached needs no wait.
    mark.sent(9);
    mark.wait(|| 9, |v| waits.push(v));
    mark.wait(|| panic!("already behind it"), |v| waits.push(v));
    assert_eq!(waits, [7]);
}

/// On the card, for both memories the fed heap is made in: an upload
/// ahead of the lists, a second one over some of its bytes, and bytes
/// the CPU writes in place beside them, are read by the next list of the
/// same call through the heap's buffer and through one placed over it,
/// and by the copy queue behind them, with nothing said by the debug
/// layer.
#[test]
#[ignore = "run alone on a hardware adapter with LARP_D3D12_DEBUG=1"]
fn uploads_reach_the_next_list_in_default_and_cpu_mapped_heaps() {
    const LINE: u64 = 1 << 16;
    const LEN: u64 = 4096;
    let host = host().expect("D3D12 host");
    let messages = host.messages.as_ref().expect("enable the D3D12 debug layer");
    let mut submitted = host.submitted.lock().unwrap();
    assert_eq!(started(), finished(), "run this test alone");
    // SAFETY: the queue lives as long as the host.
    unsafe { messages.ClearStoredMessages() };
    let (default, default_heap) = host.uav_buffer_in_heap(Pool::FedHeap, 0, 3 * LINE).unwrap();
    assert_eq!(heap_type(&default), Some(D3D12_HEAP_TYPE_DEFAULT));
    let mut heaps = vec![(default, default_heap, None)];
    if let Some((mapped, heap, data)) = host.uav_buffer_in_mapped_heap(Pool::FedHeap, 0, 3 * LINE) {
        assert_eq!(heap_type(&mapped), Some(D3D12_HEAP_TYPE_GPU_UPLOAD));
        heaps.push((mapped, heap, Some(data)));
    }
    println!("memories tested: {}", heaps.len());
    let (src, data) = host.upload_buffer(Pool::Upload, LINE).unwrap();
    let readback = host.read_back_buffer(Pool::ReadBack, 4 * LEN).unwrap();
    for (round, (dst, heap, mapped)) in heaps.iter().cycle().take(6).enumerate() {
        assert!(host.upload_list_takes(dst));
        let alias = host.uav_buffer_from(heap, LINE, 2 * LINE).unwrap();
        let number = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        let bytes = |salt: usize| (0..LEN as usize).map(|i| (i * 7 + salt + round * 31) as u8).collect::<Vec<u8>>();
        let (first, second, third, written) = (bytes(1), bytes(50), bytes(77), bytes(100));
        // SAFETY: both mappings hold the ranges, and nothing is in flight.
        unsafe {
            for (i, from) in [&first, &second, &third].into_iter().enumerate() {
                std::ptr::copy_nonoverlapping(from.as_ptr(), data.add(i * LEN as usize), from.len());
            }
            if let Some(map) = mapped {
                std::ptr::copy_nonoverlapping(written.as_ptr(), map.add(2 * LINE as usize), written.len());
            }
        }
        let copy = |at, offset, len| CopyUp { class: CopyClass::Heap, to: dst, from: &src, at, offset, len };
        let mut prelude = PreludeSends { number, leads: true, ..Default::default() };
        assert!(host.uploads_ahead(PreludeList::Uploads, &[copy(LINE, 0, LEN)], Some(&mut prelude)));
        assert!(host.uploads_ahead(PreludeList::Uploads, &[copy(LINE, LEN, LEN / 2)], Some(&mut prelude)));
        assert_eq!(prelude.uploads.ended.len(), 1, "the second drain meets the first one's bytes");
        let expected = [&second[..LEN as usize / 2], &first[LEN as usize / 2..]].concat();
        let small = host.upload_list(Some(&mut prelude)).unwrap();
        let list = small.1.clone();
        // SAFETY: live buffers that hold the ranges; waited for below.
        let result = unsafe {
            list.CopyBufferRegion(&readback, 0, &alias, 0, LEN);
            list.ResourceBarrier(&[scatter_alias_barrier(&alias)]);
            list.CopyBufferRegion(&readback, LEN, dst, LINE, LEN);
            list.CopyBufferRegion(&readback, 2 * LEN, dst, 2 * LINE, LEN);
            host.finish_upload(number, small, Some(&mut prelude));
            host.flush_prelude_sends(&mut submitted, &mut prelude);
            assert!(prelude.is_empty() && !prelude.holds_uploads());
            // The copy queue's newer bytes over the same place, behind
            // the call above, and read by the next graphics call.
            host.copy_send(number, &[copy(LINE, 2 * LEN, LEN)]);
            host.behind_copies(crate::queues::GRAPHICS);
            let small = host.small_list().unwrap();
            small.1.CopyBufferRegion(&readback, 3 * LEN, dst, LINE, LEN);
            host.finish_upload(number, small, None);
            let mark = host.signal(&mut submitted, crate::queues::GRAPHICS).unwrap();
            host.fences[crate::queues::GRAPHICS].SetEventOnCompletion(mark, HANDLE::default()).unwrap();
            host.device.GetDeviceRemovedReason().unwrap();
            let mut at = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut at)).unwrap();
            let result = std::slice::from_raw_parts(at.cast::<u8>(), 4 * LEN as usize).to_vec();
            readback.Unmap(0, Some(&D3D12_RANGE::default()));
            result
        };
        let [by_alias, by_heap, in_place, by_copy_queue] =
            std::array::from_fn(|i| &result[i * LEN as usize..][..LEN as usize]);
        assert!(by_alias == expected && by_heap == expected, "round {round}: the uploads");
        assert!(mapped.is_none() || in_place == written, "round {round}: the write in place");
        assert!(by_copy_queue == third, "round {round}: the copy queue behind them");
        FINISHED.store(number, Ordering::Release);
        bury(number);
    }
    // SAFETY: each message buffer is sized by the debug queue.
    unsafe {
        for i in 0..messages.GetNumStoredMessages() {
            let mut size = 0;
            messages.GetMessage(i, None, &mut size).unwrap();
            let mut buffer = vec![0u64; size.div_ceil(8)];
            let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
            messages.GetMessage(i, Some(message), &mut size).unwrap();
            let said = std::slice::from_raw_parts((*message).pDescription, (*message).DescriptionByteLength);
            assert!((*message).Severity.0 > D3D12_MESSAGE_SEVERITY_WARNING.0, "{}", String::from_utf8_lossy(said));
        }
    }
}
