use std::ffi::{CStr, c_char, c_void};
use std::sync::Mutex;

use std::sync::atomic::{AtomicU8, Ordering};

use super::super::playstation::tests::title_like;
use super::super::{ICON_CLASS, LIVE_PLATFORM, LOOK_MARKERS, LOOK_PROBE, Style, icon_class};
use super::{
    CLASS_LOOKUP, EXPORTED, VALUE_OBJECT, VALUE_OBJECT_OFFSET_WORDS, class_lookup, holds_object,
    redirected,
    CHOICE, Choice, InMemory, LARGEST_MOVIE_BYTES, Location, Request, TEXT_BUFFER_BYTES,
    TITLE, Title, UiString, UiText, address_text, movie_address,
};

/// A UI runtime string block: twelve bytes of header, then the text and
/// its NUL, in words so that it is aligned like the title's.
fn block(text: &[u8]) -> Vec<u64> {
    let mut bytes = vec![0u8; 12];
    bytes.extend(text);
    bytes.push(0);
    bytes.resize(bytes.len().next_multiple_of(8), 0);
    let (words, _) = bytes.as_chunks::<8>();
    words.iter().map(|word| u64::from_le_bytes(*word)).collect()
}

fn string(block: &[u64]) -> UiString {
    UiString(block.as_ptr().addr())
}

#[test]
fn an_address_in_memory_gives_its_address_length_and_tag() {
    assert_eq!(
        InMemory::parse("memory:$00000000DEADBEEF,300,0:tag-one"),
        Some(InMemory {
            address: 0xDEAD_BEEF,
            len: 300,
            tag: "tag-one",
        })
    );
}

#[test]
fn other_addresses_are_not_in_memory() {
    for text in [
        "disk:/our/movie",
        "memory:$0000000000000000,10,0:tag",
        "memory:$00000000DEADBEEF,0,0:tag",
        "memory:$00000000DEADBEEF,7,0:tag",
        "memory:$00000000DEADBEEF,ten,0:tag",
        "memory:$00000000DEADBEEF,10,0",
        "memory:$XYZ,10,0:tag",
    ] {
        assert_eq!(InMemory::parse(text), None, "{text}");
    }
    let too_large = format!("memory:$00000000DEADBEEF,{},0:tag", LARGEST_MOVIE_BYTES + 1);
    assert_eq!(InMemory::parse(&too_large), None);
    assert!(InMemory::parse("memory:$00000000DEADBEEF,8,0:tag").is_some());
}

#[test]
fn our_address_text_parses_back_to_our_movie() {
    let movie = [1u8; 9];

    let text = address_text(&movie, "our.movie").unwrap();

    assert_eq!(
        InMemory::parse(text.to_str().unwrap()),
        Some(InMemory {
            address: movie.as_ptr().addr(),
            len: 9,
            tag: "darner:our.movie",
        })
    );
}

#[test]
fn a_string_gives_its_text_whatever_its_flag_bits() {
    let block = block(b"memory:$1,2,0:tag");

    // SAFETY: the block is ours and ends in a NUL.
    let read = unsafe { UiText::read(UiString(block.as_ptr().addr() | 2)) };

    assert_eq!(read.as_ref().map(UiText::as_str), Some("memory:$1,2,0:tag"));
}

#[test]
fn a_null_an_empty_an_overlong_or_a_wrapping_string_gives_nothing() {
    let empty = block(b"");
    let longest = block(&[b'a'; TEXT_BUFFER_BYTES - 1]);
    let overlong = block(&[b'a'; TEXT_BUFFER_BYTES]);

    // SAFETY: a null string and one whose text would start past the end
    // of the address space are not read; the blocks are ours, end in a
    // NUL and are read no further than it.
    let read = unsafe {
        [
            UiText::read(UiString(1)).is_some(),
            UiText::read(UiString(usize::MAX)).is_some(),
            UiText::read(string(&empty)).is_some(),
            UiText::read(string(&longest)).is_some(),
            UiText::read(string(&overlong)).is_some(),
        ]
    };

    assert_eq!(read, [false, false, false, true, false]);
}

#[test]
fn only_two_kinds_of_request_are_acted_on() {
    assert_eq!(Request::try_from(0), Ok(Request::HandedOver));
    assert_eq!(Request::try_from(3), Ok(Request::LoadedByAMovie));
    for kind in [1, 2, 4, u32::MAX] {
        assert_eq!(Request::try_from(kind), Err(kind));
    }
}

/// A stand-in for the title's function: the answer is the string its
/// first argument names.
unsafe extern "system" fn build_address(
    this: *mut c_void,
    out: *mut UiString,
    _: *const Location,
) {
    // SAFETY: the test passes a live answer slot.
    unsafe { out.write(UiString(this.addr())) };
}

static ASSIGNED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// A stand-in for the title's string assignment: it records the text.
unsafe extern "system" fn assign_string(_: *mut UiString, text: *const c_char) {
    // SAFETY: the hook passes NUL-terminated text.
    let text = unsafe { CStr::from_ptr(text) }.to_str().unwrap().to_owned();
    ASSIGNED.lock().unwrap().push(text);
}

/// Asks the hook as the UI runtime would: `kind` of request, the name
/// `name` names, and the store's answer `answer` names. Returns the
/// texts the hook assigned.
fn ask(kind: u32, name: &[u64], answer: &[u64]) -> Vec<String> {
    let location = Location {
        kind,
        name: string(name),
    };
    let mut out = UiString(0);
    movie_address(
        answer.as_ptr().cast_mut().cast(),
        &raw mut out,
        &raw const location,
    );
    assert_eq!(out.0, answer.as_ptr().addr());
    std::mem::take(&mut *ASSIGNED.lock().unwrap())
}

fn in_memory(movie: &[u8], tag: &str) -> Vec<u64> {
    block(
        format!(
            "memory:${:016X},{},0:{tag}",
            movie.as_ptr().addr(),
            movie.len()
        )
        .as_bytes(),
    )
}

/// What the test's pick gives: 0 the title's own, 1 key caps, 2
/// PlayStation symbols.
static WANTED: AtomicU8 = AtomicU8::new(1);

fn want(style: Option<Style>) {
    let code = match style {
        None => 0,
        Some(Style::KeyCaps) => 1,
        Some(Style::PlayStation) => 2,
    };
    WANTED.store(code, Ordering::Relaxed);
}

#[test]
fn a_movie_loaded_by_name_is_answered_with_the_redrawn_copy_of_what_the_store_holds() {
    assert!(
        TITLE
            .set(Title {
                build_address,
                assign_string,
            })
            .is_ok()
    );
    assert!(
        CHOICE
            .set(Choice {
                styles: vec![Style::KeyCaps, Style::PlayStation],
                pick: Box::new(|| match WANTED.load(Ordering::Relaxed) {
                    1 => Some(Style::KeyCaps),
                    2 => Some(Style::PlayStation),
                    _ => None,
                }),
            })
            .is_ok()
    );
    let name = block(b"our.movie");
    // Drawn like the title's, so that both styles can redraw it.
    let icons = title_like();
    let again = icons.clone();
    let other = [&b"GFX\x0b"[..], &13u32.to_le_bytes(), &[0; 5]].concat();
    let (one, two) = (in_memory(&icons, "tag-one"), in_memory(&again, "tag-two"));

    // Nothing is kept yet: the title's answer stands.
    assert_eq!(ask(3, &name, &one), [""; 0]);

    assert_eq!(ask(0, &name, &one), [""; 0]);
    let served = ask(3, &name, &one);
    assert_eq!(served.len(), 1);
    let ours = InMemory::parse(&served[0]).unwrap();
    assert_eq!(ours.tag, "darner:our.movie");
    assert_ne!(ours.address, icons.as_ptr().addr());
    // Only a movie loaded by a movie is answered with the copy.
    assert_eq!(ask(2, &name, &one), [""; 0]);

    // The same movie under another tag shares the copy.
    assert_eq!(ask(0, &name, &two), [""; 0]);
    assert_eq!(ask(3, &name, &two), served);

    // The tag at another address is not the movie the copy was made of.
    let moved = in_memory(&again, "tag-one");
    assert_eq!(ask(3, &name, &moved), [""; 0]);

    // Another movie handed over under the tag ends the copy's use there.
    let replaced = in_memory(&other, "tag-one");
    assert_eq!(ask(0, &name, &replaced), [""; 0]);
    assert_eq!(ask(3, &name, &one), [""; 0]);
    assert_eq!(ask(3, &name, &two), served);

    // The style is picked again on every load: the last device used
    // changes what the next load shows.
    want(Some(Style::PlayStation));
    let symbols = ask(3, &name, &two);
    assert_eq!(symbols.len(), 1);
    assert_ne!(symbols, served);
    assert_eq!(InMemory::parse(&symbols[0]).unwrap().tag, "darner:our.movie");
    // The title's own Xbox pictures are served as our copy too, so that
    // it carries every look's alternate classes.
    want(None);
    let xbox = ask(3, &name, &two);
    assert_eq!(xbox.len(), 1);
    assert_ne!(xbox, served);
    assert_ne!(xbox, symbols);
    want(Some(Style::KeyCaps));
    assert_eq!(ask(3, &name, &two), served);
    want(Some(Style::PlayStation));
    assert_eq!(ask(3, &name, &two), symbols, "each style is drawn once");

    // Every served copy exports each look's icons, and an icon's class
    // is looked up as its live class, which shows the look picked now:
    // the probe the live icons ask each frame names that look's marker.
    let exported = EXPORTED.each_ref().map(|look| look.load(Ordering::Relaxed));
    assert!(exported.iter().all(|&numbers| numbers != 0), "{exported:x?}");
    let number = exported[1].trailing_zeros();
    let class = [ICON_CLASS, number.to_string().as_bytes()].concat();
    let live = icon_class(LIVE_PLATFORM, number);
    assert_eq!(redirected(&class).map(<[u8]>::to_vec), Some(live));
    want(Some(Style::PlayStation));
    assert_eq!(redirected(LOOK_PROBE), Some(LOOK_MARKERS[2]));
    want(Some(Style::KeyCaps));
    assert_eq!(redirected(LOOK_PROBE), Some(LOOK_MARKERS[1]));
    want(None);
    assert_eq!(redirected(LOOK_PROBE), Some(LOOK_MARKERS[0]));
    // Other classes, and icons no copy exports, are looked up as asked.
    assert_eq!(redirected(b"platform_xbsx.input_icons.Main"), None);
    assert_eq!(redirected(b"rockstar.input_icons.InputIconV2"), None);
    let all = exported.iter().fold(0, |all, &look| all | look);
    let missing = (0..u64::BITS).find(|&n| all & (1 << n) == 0).unwrap();
    assert_eq!(redirected(&[ICON_CLASS, missing.to_string().as_bytes()].concat()), None);
}

/// What the stand-in lookup answers for a name of ours.
static ALTERNATE_ANSWER: AtomicU8 = AtomicU8::new(0);
/// The names the stand-in lookup was asked, in order.
static ASKED: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
/// The object the stand-in answers for the title's own name.
const TITLES_CLASS: usize = 0x7171;
/// The object it answers for a name of ours that is found.
const OUR_CLASS: usize = 0x0042;

/// A value as the lookup writes it: its kind in the first word, an
/// object's pointer at `VALUE_OBJECT_OFFSET_WORDS`.
fn value(kind: u32, object: usize) -> [u32; 8] {
    let mut words = [0u32; 8];
    words[0] = kind;
    let pointer = object.to_le_bytes();
    for (word, bytes) in words[VALUE_OBJECT_OFFSET_WORDS..].iter_mut().zip(pointer.chunks(4)) {
        *word = u32::from_le_bytes(bytes.try_into().unwrap());
    }
    words
}

/// Stands in for the title's lookup: the title's own names are found;
/// a name of ours gets [`ALTERNATE_ANSWER`] (0 found, 1 a null object,
/// 2 a value of another kind).
unsafe extern "system" fn stand_in(_vm: usize, _domain: usize, out: *mut u32, name: *const u8, len: u32) {
    // SAFETY: the name the hook passes, `len` bytes long.
    let name = unsafe { std::slice::from_raw_parts(name, len as usize) }.to_vec();
    let ours = LOOK_MARKERS.contains(&&*name);
    ASKED.lock().unwrap().push(name);
    let answer = match (ours, ALTERNATE_ANSWER.load(Ordering::Relaxed)) {
        (false, _) => value(VALUE_OBJECT, TITLES_CLASS),
        (true, 0) => value(VALUE_OBJECT, OUR_CLASS),
        (true, 1) => value(VALUE_OBJECT, 0),
        (true, _) => value(0, 0),
    };
    // SAFETY: the test's answer buffer, as long as `answer`.
    unsafe { std::ptr::copy_nonoverlapping(answer.as_ptr(), out, answer.len()) };
}

#[test]
fn a_lookup_of_ours_that_finds_no_class_falls_back_to_the_titles_name() {
    CLASS_LOOKUP.store(stand_in as *const () as usize, Ordering::Release);
    // The live icons' probe is always looked up as a name of ours.
    let asked = LOOK_PROBE;
    let object = |out: &[u32; 8]| {
        let mut pointer = [0u8; 8];
        for (bytes, word) in pointer.chunks_mut(4).zip(&out[VALUE_OBJECT_OFFSET_WORDS..]) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        usize::from_le_bytes(pointer)
    };
    for (answer, expected, calls) in [(0, OUR_CLASS, 1), (1, TITLES_CLASS, 2), (2, TITLES_CLASS, 2)] {
        ALTERNATE_ANSWER.store(answer, Ordering::Relaxed);
        ASKED.lock().unwrap().clear();
        let mut out = [0u32; 8];
        // SAFETY: a value buffer of eight words and a name of `asked.len()` bytes.
        unsafe { class_lookup(0, 0, out.as_mut_ptr(), asked.as_ptr(), asked.len() as u32) };
        let names = ASKED.lock().unwrap().clone();
        assert_eq!(names.len(), calls, "answer {answer}: {names:?}");
        assert!(LOOK_MARKERS.contains(&&*names[0]), "ours is asked first");
        if calls == 2 {
            assert_eq!(names[1], asked, "then the title's own name");
        }
        assert_eq!(object(&out), expected, "answer {answer}");
    }
}

#[test]
fn only_an_object_with_a_pointer_counts_as_a_found_class() {
    // SAFETY: null, or values of eight words.
    unsafe {
        assert!(!holds_object(std::ptr::null()));
        assert!(holds_object(value(VALUE_OBJECT, OUR_CLASS).as_ptr()));
        assert!(!holds_object(value(VALUE_OBJECT, 0).as_ptr()));
        assert!(!holds_object(value(0, OUR_CLASS).as_ptr()));
        assert!(!holds_object(value(VALUE_OBJECT | 0x20, 0).as_ptr()));
    }
}
