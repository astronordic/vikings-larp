use super::*;
use std::cell::Cell;
use std::sync::Barrier;
use std::time::Duration;

thread_local! {
    /// Run by this thread's next close once its upload is queued and
    /// the lock let go, before it reads its bytes.
    static COPYING: Cell<Option<Box<dyn FnOnce()>>> = const { Cell::new(None) };
}

/// A close on this thread is about to copy its bytes, its upload queued.
pub(super) fn copying() {
    if let Some(then) = COPYING.take() {
        then();
    }
}

thread_local! {
    /// Run by this thread's next close once it holds its copy's own
    /// lock, before it cuts.
    static CLOSING: Cell<Option<Box<dyn FnOnce()>>> = const { Cell::new(None) };
}

/// A close on this thread holds its copy's lock and is about to cut.
pub(super) fn closing() {
    if let Some(then) = CLOSING.take() {
        then();
    }
}

/// The uploads' list with plain memory for title bytes and pieces: what
/// `OWNED_SENDS` keeps, and the closes and takes as [`owned_upload`]
/// and [`owned_sends`] make them.
struct Model {
    writers: Writers,
    list: Mutex<(Vec<usize>, usize)>,
    pieces: Vec<Vec<AtomicU8>>,
}

impl Model {
    fn new(pieces: usize, len: usize) -> Model {
        Model {
            writers: Writers::new(),
            list: Mutex::new((Vec::new(), 0)),
            pieces: (0..pieces).map(|_| (0..len).map(|_| AtomicU8::new(0)).collect()).collect(),
        }
    }

    /// A close: the upload out of `piece` queued and its writer counted
    /// in one section, then `title` copied into the piece with the lock
    /// let go, `midway` run at its middle.
    fn close(&self, piece: usize, title: &[AtomicU8], midway: impl FnOnce()) {
        self.close_of(&Mutex::new(()), piece, title, midway)
    }

    /// [`Model::close`] of the object whose own lock is `object`, held
    /// from before the cut until the bytes are in the piece.
    fn close_of(&self, object: &Mutex<()>, piece: usize, title: &[AtomicU8], midway: impl FnOnce()) {
        let _closing = object.lock().unwrap();
        let writing = {
            let mut list = self.list.lock().unwrap();
            list.0.push(piece);
            self.writers.enter(list.1)
        };
        let into = &self.pieces[piece];
        let half = title.len() / 2;
        for i in 0..half {
            into[i].store(title[i].load(Ordering::Relaxed), Ordering::Relaxed);
        }
        midway();
        for i in half..title.len() {
            into[i].store(title[i].load(Ordering::Relaxed), Ordering::Relaxed);
        }
        drop(writing);
    }

    /// A take: the pieces queued, in order, once their bytes are in.
    fn take(&self) -> Vec<usize> {
        let (taken, generation) = {
            let mut list = self.list.lock().unwrap();
            let generation = list.1;
            list.1 = generation.wrapping_add(1);
            (std::mem::take(&mut list.0), generation)
        };
        self.writers.wait(generation);
        taken
    }

    fn bytes(&self, piece: usize) -> Vec<u8> {
        self.pieces[piece].iter().map(|b| b.load(Ordering::Relaxed)).collect()
    }
}

fn title(len: usize, value: u8) -> Vec<AtomicU8> {
    (0..len).map(|_| AtomicU8::new(value)).collect()
}

#[test]
fn only_the_last_writer_wakes_a_blocked_take() {
    let writers = Writers::new();
    let (first, second) = (writers.enter(4), writers.enter(4));
    let other = writers.enter(5);
    assert_eq!([writers.writing[0].load(Ordering::Relaxed), writers.writing[1].load(Ordering::Relaxed)], [2, 1]);
    writers.blocked.store(1, Ordering::Relaxed);
    writers.leave(first.writing, |_| panic!("another close of the generation is still copying"));
    let mut woken = None;
    writers.leave(second.writing, |address| woken = Some(address));
    assert_eq!(woken, Some(writers.writing[0].as_ptr().cast_const().cast()));
    // Nobody blocked: no call into the system.
    writers.blocked.store(0, Ordering::Relaxed);
    writers.leave(other.writing, |_| panic!("no take is blocked"));
    assert_eq!([writers.writing[0].load(Ordering::Relaxed), writers.writing[1].load(Ordering::Relaxed)], [0, 0]);
    // (Left by hand above: their drops would leave again.)
    std::mem::forget((first, second, other));
}

#[test]
fn a_take_waits_for_the_closes_it_took_and_not_for_later_ones() {
    let writers = Writers::new();
    let taken = writers.enter(0);
    // Queued after the take ended generation 0: the next take's.
    let later = writers.enter(1);
    let returned = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let take = scope.spawn(|| {
            writers.wait(0);
            returned.store(true, Ordering::Release);
        });
        // Past the spin and yield phases, blocked on the count.
        let began = std::time::Instant::now();
        while writers.blocked.load(Ordering::Acquire) == 0 && began.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert_eq!(writers.blocked.load(Ordering::Acquire), 1);
        assert!(!returned.load(Ordering::Acquire), "returned while a close it took was still copying");
        drop(taken);
        take.join().unwrap();
    });
    assert!(returned.load(Ordering::Acquire));
    assert_eq!(writers.blocked.load(Ordering::Acquire), 0);
    // The later close is still copying: nothing of generation 0 waits
    // for it.
    writers.wait(0);
    assert_eq!(writers.waited[0].load(Ordering::Relaxed), 1, "only the first take had to yield");
    drop(later);
    writers.wait(1);
}

#[test]
fn a_take_lends_a_close_its_priority_before_it_yields() {
    let writers = Writers::new();
    let enter = || std::mem::forget(writers.enter(0));
    let leave = || writers.leave(&writers.writing[0], crate::fence::wake_address);
    lend::tests::assert_not_held_off(enter, leave, || writers.wait(0));
}

#[test]
fn every_upload_taken_has_its_bytes_once_the_take_returns() {
    const CLOSERS: usize = 6;
    const EACH: usize = 300;
    const LEN: usize = 8 << 10;
    let model = Model::new(CLOSERS * EACH, LEN);
    let titles: Vec<Vec<AtomicU8>> = (0..CLOSERS).map(|t| title(LEN, t as u8 + 1)).collect();
    let stop = AtomicBool::new(false);
    let mut checked = 0;
    std::thread::scope(|scope| {
        let closers: Vec<_> = (0..CLOSERS)
            .map(|t| {
                let (model, titles) = (&model, &titles);
                scope.spawn(move || {
                    for i in 0..EACH {
                        model.close(t * EACH + i, &titles[t], || {});
                    }
                })
            })
            .collect();
        let taker = scope.spawn(|| {
            let mut seen = 0;
            let mut next = [0usize; CLOSERS];
            while !stop.load(Ordering::Acquire) || seen < CLOSERS * EACH {
                for piece in model.take() {
                    let (t, i) = (piece / EACH, piece % EACH);
                    assert_eq!(i, next[t], "closer {t}'s uploads out of the order it cut them in");
                    next[t] += 1;
                    assert!(
                        model.pieces[piece].iter().all(|b| b.load(Ordering::Relaxed) == t as u8 + 1),
                        "an upload taken before its bytes were all in its piece"
                    );
                    seen += 1;
                }
                std::thread::yield_now();
            }
            seen
        });
        for closer in closers {
            closer.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        checked = taker.join().unwrap();
    });
    assert_eq!(checked, CLOSERS * EACH);
}

/// Two closes of one object, the second begun and ended inside the
/// first one's copy, with the object written in between: the uploads
/// reach the card in the order they were cut, the first one holds no
/// byte older than its cut, the second all of the later bytes, and the
/// card ends with them.
#[test]
fn a_close_inside_another_ones_copy_lands_after_it_with_the_later_bytes() {
    const LEN: usize = 4096;
    let model = Model::new(2, LEN);
    let object = title(LEN, 1);
    let (midway, resume) = (Barrier::new(2), Barrier::new(2));
    std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            model.close(0, &object, || {
                midway.wait();
                resume.wait();
            })
        });
        midway.wait();
        // The first close has cut and is half copied. The title writes
        // the object and closes it again on this thread.
        for b in &object {
            b.store(2, Ordering::Relaxed);
        }
        model.close(1, &object, || {});
        // A take now finds both and waits for the first.
        let take = scope.spawn(|| model.take());
        let began = std::time::Instant::now();
        while model.writers.blocked.load(Ordering::Acquire) == 0 && began.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(!take.is_finished(), "returned with the first close half copied");
        resume.wait();
        first.join().unwrap();
        assert_eq!(take.join().unwrap(), [0, 1], "in the order they were cut, not the order their copies ended");
    });
    let (first, second) = (model.bytes(0), model.bytes(1));
    assert_eq!(&first[..LEN / 2], &[1; LEN / 2][..], "read before the write");
    assert_eq!(&first[LEN / 2..], &[2; LEN / 2][..], "read after it: newer than its cut, never older");
    assert_eq!(second, [2; LEN]);
    // The card, with both applied in the list's order.
    let mut card = [0u8; LEN];
    for upload in [&first, &second] {
        card.copy_from_slice(upload);
    }
    assert_eq!(card, [2; LEN]);
}

/// Two closes of one object with a take between their cuts: the take
/// ends the generation while the first close is half copied, and the
/// title writes the object and closes it again. The second close is
/// not cut while the first still reads, so the take that got the first
/// never sends it beside an upload of the same object still being
/// read for, and the second, whole, is the next take's.
#[test]
fn a_second_close_of_an_object_is_cut_only_when_the_first_has_read_across_a_take() {
    const LEN: usize = 4096;
    let model = Model::new(2, LEN);
    let object = title(LEN, 1);
    let lock = Mutex::new(());
    let (midway, resume) = (Barrier::new(2), Barrier::new(2));
    let closing = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            model.close_of(&lock, 0, &object, || {
                midway.wait();
                resume.wait();
            })
        });
        midway.wait();
        // The first close has cut in generation 0 and is half copied.
        // A take ends that generation and waits for it.
        let take = scope.spawn(|| model.take());
        let began = std::time::Instant::now();
        while model.writers.blocked.load(Ordering::Acquire) == 0 && began.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert_eq!(model.list.lock().unwrap().1, 1, "the take ended generation 0");
        // The title writes the object and closes it again.
        let second = scope.spawn(|| {
            for b in &object {
                b.store(2, Ordering::Relaxed);
            }
            closing.store(true, Ordering::Release);
            model.close_of(&lock, 1, &object, || {});
        });
        while !closing.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(50));
        assert!(model.list.lock().unwrap().0.is_empty(), "the second close cut while the first was still reading");
        assert_eq!(model.writers.writing[1].load(Ordering::Acquire), 0, "the second close is no writer yet");
        assert!(!take.is_finished() && !second.is_finished());
        resume.wait();
        first.join().unwrap();
        assert_eq!(take.join().unwrap(), [0], "the take that ended generation 0 got the first close alone");
        second.join().unwrap();
    });
    assert_eq!(model.take(), [1], "the second close is the next take's");
    assert_eq!(model.bytes(1), [2; LEN], "read whole, after the first close had read");
    // (The title wrote while the first close read: that upload holds
    // bytes of before and after the write, none older than its cut.)
    assert!(model.bytes(0).iter().all(|&b| b == 1 || b == 2));
    let mut card = [0u8; LEN];
    for upload in [model.bytes(0), model.bytes(1)] {
        card.copy_from_slice(&upload);
    }
    assert_eq!(card, [2; LEN]);
}

/// The bytes of `send` in its upload memory.
fn uploaded(send: &OwnedSend) -> Vec<u8> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RANGE;

    let (from, len) = (send.offset as usize, send.len as usize);
    let read = D3D12_RANGE { Begin: from, End: from + len };
    let mut data = std::ptr::null_mut();
    // SAFETY: an upload buffer the send holds, with no GPU user (nothing
    // is submitted); the extra mapping is balanced before returning.
    unsafe {
        send.upload.Map(0, Some(&read), Some(&mut data)).unwrap();
        assert!(!data.is_null());
        let bytes = std::slice::from_raw_parts(data.cast::<u8>().add(from), len).to_vec();
        send.upload.Unmap(0, Some(&D3D12_RANGE::default()));
        bytes
    }
}

/// Takes are numbered above every finished submission, as a real one
/// is: no arena rewinds while a test still reads its pieces.
fn take(number: &mut u64) -> Vec<OwnedSend> {
    *number += 1;
    owned_sends(*number)
}

/// A taken buffer over `bytes`, with its copy made and nothing queued.
struct Taken(usize);

impl Taken {
    fn new(bytes: &[u8]) -> (Taken, Arc<Shadow>) {
        let start = bytes.as_ptr() as usize;
        assert!(crate::regions::take(start, bytes.len()));
        let taken = Taken(start);
        insert(start, start as u64, bytes.len() as u64, Registered::Taken(false));
        let copy = find(start as u64, bytes.len() as u64).expect("a taken buffer's copy");
        assert!(copy.taken && copy.owned() && copy.readback.is_none());
        (taken, copy)
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        COPYING.set(None);
        CLOSING.set(None);
        unregister_from(buffers_mut, self.0, self.0 as u64, crate::descriptor::stage::changed, drop);
        crate::regions::untake(self.0);
    }
}

fn device() {
    crate::host::host().expect("a D3D12 device with enhanced barriers");
    assert!(copy_off_lock(), "run without LARP_UNLOCK_COPY_OFFLOCK=0");
    assert!(buffers().is_empty() && !owned_sends_waiting(), "run in isolation");
}

/// One close on the real path: its upload is queued and the lock let go
/// before it reads; the title writes the buffer meanwhile; a take on
/// another thread waits for the copy and gets the later bytes.
#[test]
#[ignore = "requires an isolated process and a D3D12 device with enhanced barriers"]
fn a_close_reads_with_the_lock_let_go_and_a_take_waits_for_it() {
    device();
    let mut number = 0;
    let mut bytes = vec![0x11u8; 20_003];
    let at = bytes.as_ptr() as u64;
    let (_taken, copy) = Taken::new(&bytes);
    let (took, taken) = std::sync::mpsc::channel();
    let title = bytes.as_mut_ptr() as usize;
    let len = bytes.len();
    let reached = std::rc::Rc::new(Cell::new(false));
    let seen = reached.clone();
    COPYING.set(Some(Box::new(move || {
        seen.set(true);
        assert!(OWNED_SENDS.try_lock().is_ok(), "the close reads its bytes under the uploads' lock");
        assert!(owned_sends_waiting());
        assert_eq!(OWNED_SENDS.lock().unwrap().sends.len(), 1, "queued before its bytes are read");
        std::thread::spawn(move || {
            let mut number = 100;
            let sends = take(&mut number);
            let bytes: Vec<Vec<u8>> = sends.iter().map(uploaded).collect();
            took.send((sends, bytes)).unwrap();
        });
        assert!(
            taken.recv_timeout(Duration::from_millis(100)).is_err(),
            "a take returned an upload whose bytes were not read yet"
        );
        // The title writes after the cut and before the read.
        // SAFETY: the test's own buffer, alive until the test ends.
        unsafe { std::slice::from_raw_parts_mut(title as *mut u8, len) }.fill(0x22);
        COPYING.set(Some(Box::new(move || {
            let (sends, bytes) = taken.recv_timeout(Duration::from_secs(10)).expect("the take ends once the close has copied");
            assert_eq!(sends.len(), 1);
            assert_eq!(bytes[0], vec![0x22; len], "the upload holds the bytes as the close read them, after its cut");
        })));
    })));
    assert_eq!(taken_written(at), Some(true));
    assert!(reached.get(), "the close did not copy with the lock let go");
    // The close has returned: the take's wait is over.
    COPYING.take().expect("the check of what the take got")();
    assert!(!owned_sends_waiting());
    assert!(take(&mut number).is_empty());
    drop(copy);
    drop(bytes);
}

/// Two closes of one buffer on the real path with a take between
/// their cuts: while the first reads, a take ends the generation and
/// the title writes the buffer and closes it again on another thread.
/// The second close is not cut until the first has read; the take gets
/// the first alone and the next take the second, whole.
#[test]
#[ignore = "requires an isolated process and a D3D12 device with enhanced barriers"]
fn a_second_close_of_a_buffer_waits_for_the_first_ones_read_across_a_take() {
    device();
    let mut bytes = vec![0x11u8; 20_003];
    let at = bytes.as_ptr() as u64;
    let (title, len) = (bytes.as_mut_ptr() as usize, bytes.len());
    let (_taken, copy) = Taken::new(&bytes);
    let (took, taken) = std::sync::mpsc::channel();
    let (closed, second) = std::sync::mpsc::channel();
    let reached = std::rc::Rc::new(Cell::new(false));
    let seen = reached.clone();
    COPYING.set(Some(Box::new(move || {
        seen.set(true);
        // A take ends the generation the first close cut in.
        std::thread::spawn(move || {
            let mut number = 100;
            let sends = take(&mut number);
            let bytes: Vec<Vec<u8>> = sends.iter().map(uploaded).collect();
            took.send((sends, bytes)).unwrap();
        });
        let began = std::time::Instant::now();
        while OWNED_SENDS.lock().unwrap().generation == 0 && began.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(OWNED_SENDS.lock().unwrap().sends.is_empty(), "the take has the first close's upload");
        // The title writes the buffer and closes it again elsewhere.
        let (about, about_to) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            // SAFETY: the test's own buffer, alive until the test ends.
            unsafe { std::slice::from_raw_parts_mut(title as *mut u8, len) }.fill(0x22);
            about.send(()).unwrap();
            CLOSING.set(Some(Box::new(|| {
                assert!(OWNED_SENDS.try_lock().is_ok(), "the copy's own lock is taken with the uploads' lock held");
            })));
            closed.send(taken_written(at)).unwrap();
        });
        about_to.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            OWNED_SENDS.lock().unwrap().sends.is_empty() && !owned_sends_waiting(),
            "the second close cut while the first was still reading"
        );
        assert!(taken.try_recv().is_err(), "the take returned while the first close was still reading");
        COPYING.set(Some(Box::new(move || {
            let (sends, bytes) = taken.recv_timeout(Duration::from_secs(10)).expect("the take ends once the first close has read");
            assert_eq!(sends.len(), 1, "the take that ended the generation got the first close alone");
            assert_eq!(bytes[0].len(), len);
        })));
    })));
    assert_eq!(taken_written(at), Some(true));
    assert!(reached.get(), "the close did not copy with the lock let go");
    COPYING.take().expect("the check of what the take got")();
    // The first close has returned: the second cuts now, and reads.
    assert_eq!(second.recv_timeout(Duration::from_secs(10)).expect("the second close ends"), Some(true));
    let mut number = 200;
    let sends = take(&mut number);
    assert_eq!(sends.len(), 1);
    assert_eq!(uploaded(&sends[0]), vec![0x22; len], "the second close's upload holds the later bytes, whole");
    assert!(!owned_sends_waiting());
    drop(copy);
    drop(bytes);
}

/// Closes of several buffers on several threads while another thread
/// takes: every upload taken is one whole snapshot, and each buffer's
/// come in the order it closed.
#[test]
#[ignore = "requires an isolated process and a D3D12 device with enhanced barriers"]
fn closes_on_many_threads_are_taken_whole_and_in_each_buffers_order() {
    const CLOSERS: usize = 4;
    const CLOSES: u8 = 200;
    const LEN: usize = 12_291;
    device();
    let mut buffers: Vec<Vec<u8>> = (0..CLOSERS).map(|_| vec![0u8; LEN]).collect();
    let registered: Vec<(Taken, Arc<Shadow>)> = buffers.iter().map(|b| Taken::new(b)).collect();
    let copies: Vec<usize> = registered.iter().map(|(_, copy)| Arc::as_ptr(copy) as usize).collect();
    let stop = AtomicBool::new(false);
    let mut last = [0u8; CLOSERS];
    std::thread::scope(|scope| {
        let closers: Vec<_> = buffers
            .iter_mut()
            .map(|bytes| {
                scope.spawn(move || {
                    let at = bytes.as_ptr() as u64;
                    for version in 1..=CLOSES {
                        bytes.fill(version);
                        assert_eq!(taken_written(at), Some(true));
                    }
                })
            })
            .collect();
        let taker = scope.spawn(|| {
            let mut number = 0;
            let mut last = [0u8; CLOSERS];
            loop {
                let done = stop.load(Ordering::Acquire);
                for send in take(&mut number) {
                    let which = copies.iter().position(|&c| c == Arc::as_ptr(&send.copy) as usize).expect("a copy of the test's");
                    let bytes = uploaded(&send);
                    let version = bytes[0];
                    assert!(bytes.iter().all(|&b| b == version), "an upload taken before its bytes were all in its piece");
                    assert_eq!(version, last[which] + 1, "buffer {which}'s uploads out of the order it closed in");
                    last[which] = version;
                }
                if done {
                    break last;
                }
                std::thread::yield_now();
            }
        });
        for closer in closers {
            closer.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        last = taker.join().unwrap();
    });
    assert_eq!(last, [CLOSES; CLOSERS]);
    assert!(!owned_sends_waiting());
    drop(registered);
}
