//! Hands the redrawn icon movie to the title.
//!
//! The UI runtime asks one title function, through a pointer, for the address
//! of every movie it loads. [`install`] puts [`movie_address`] in that
//! pointer. The streaming store hands a movie over as an address in memory;
//! when that movie is the icon movie, a redrawn copy is kept. A movie that
//! later loads the icon movie by name is answered with the copy's address;
//! one that asks while the copy is still being drawn gets the original.
//! Nothing else about a request changes.
//!
//! The copy carries every look, each under its own class names. A second
//! hook ([`class_lookup`]) answers the title's lookup of an icon class with a
//! live icon that holds all the looks and shows the one [`Pick`] gives now,
//! so prompts already on screen follow the last device used.

use std::cell::OnceCell;
use std::ffi::{CString, c_char, c_void};
use std::mem::offset_of;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use larp_formats::gfx;
use larp_loader::{LoadedImage, SlotError};

use super::{
    Exported, HookOffsets, ICON_CLASS, LIVE_PLATFORM, LOOK_MARKERS, LOOK_PROBE, Refusal, Style,
    font::Fonts, icon_class, icon_number, with_alternates,
};

/// The size of the buffer a string's text is read into: text of 511 bytes
/// and its NUL at most.
const TEXT_BUFFER_BYTES: usize = 512;
/// The largest movie copied: the icon movie is 28 KB (Series 1.0.2.1), and
/// a larger one costs a copy and a parse on the loading thread for nothing.
const LARGEST_MOVIE_BYTES: usize = 256 << 10;
/// The most distinct icon movies redrawn in one run; the title has one.
const MOST_DRAWN: usize = 8;
/// The most places in the store remembered at once; the oldest go first.
const MOST_STORED: usize = 64;
/// A UI runtime string is a pointer to a block, with flags in these bits
/// (seen in the strings the title passes, Series 1.0.2.1).
const STRING_FLAG_MASK: usize = 3;
/// Where the text starts in a string's block, after a size and a count
/// (seen there too).
const STRING_TEXT_OFFSET_BYTES: usize = 12;

/// A UI runtime string: a pointer to a block, with flags in its low bits.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
struct UiString(usize);

/// The start of what the UI runtime passes to describe the movie it wants:
/// the kind of request and the movie's name. The parent's path follows, and
/// is not read.
#[repr(C)]
struct Location {
    kind: u32,
    name: UiString,
}

const _: () = assert!(offset_of!(Location, kind) == 0 && offset_of!(Location, name) == 8);

/// The requests the hook acts on, by the kind the record names (seen in the
/// title's requests while its first screen loads, Series 1.0.2.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Request {
    /// Kind 0: the streaming store has just read the movie into memory.
    HandedOver,
    /// Kind 3: a movie loads another movie by name.
    LoadedByAMovie,
}

impl TryFrom<u32> for Request {
    type Error = u32;

    fn try_from(kind: u32) -> Result<Self, u32> {
        match kind {
            0 => Ok(Self::HandedOver),
            3 => Ok(Self::LoadedByAMovie),
            other => Err(other),
        }
    }
}

type BuildAddress = unsafe extern "system" fn(*mut c_void, *mut UiString, *const Location);
type AssignString = unsafe extern "system" fn(*mut UiString, *const c_char);

/// The title's own functions, set once before the pointer is replaced.
struct Title {
    build_address: BuildAddress,
    assign_string: AssignString,
}

static TITLE: OnceLock<Title> = OnceLock::new();

/// Picks what one load of the icon movie shows: `None` for the title's own
/// Xbox pictures.
pub type Pick = Box<dyn Fn() -> Option<Style> + Send + Sync>;

/// The styles the icon movie is redrawn in when the store hands it over,
/// and what picks among them on each load; set once with the hook.
struct Choice {
    styles: Vec<Style>,
    pick: Pick,
}

static CHOICE: OnceLock<Choice> = OnceLock::new();

/// The styles drawn; key caps until the hook is placed.
fn styles() -> &'static [Style] {
    CHOICE.get().map_or(&[Style::KeyCaps], |choice| &choice.styles)
}

/// What this load shows; key caps until the hook is placed.
fn pick() -> Option<Style> {
    CHOICE.get().map_or(Some(Style::KeyCaps), |choice| (choice.pick)())
}

/// The choice last logged ([`choice_code`]), so that each change is logged
/// once.
static LOGGED: AtomicU8 = AtomicU8::new(u8::MAX);

fn choice_code(style: Option<Style>) -> u8 {
    match style {
        None => 0,
        Some(Style::KeyCaps) => 1,
        Some(Style::PlayStation) => 2,
    }
}

/// Logs what the title loads the icon movie with, when it changed.
fn log_choice(style: Option<Style>) {
    if LOGGED.swap(choice_code(style), Ordering::Relaxed) == choice_code(style) {
        return;
    }
    match style {
        None => tracing::info!("prompts: the title loads the icon movie with its Xbox pictures"),
        Some(Style::KeyCaps) => tracing::info!("prompts: the title loads the icon movie with key caps"),
        Some(Style::PlayStation) => {
            tracing::info!("prompts: the title loads the icon movie with PlayStation symbols");
        }
    }
}

/// Warnings logged once each, however often their cause comes back.
#[derive(Clone, Copy, Debug)]
enum Warning {
    Unreadable,
    NothingDrawn,
    TooManyMovies,
    NoAlternates,
}

static WARNED: AtomicU8 = AtomicU8::new(0);

fn warn_once(warning: Warning) {
    let bit = 1 << warning as u8;
    if WARNED.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
        tracing::warn!(
            ?warning,
            "prompts: the icon movie keeps its gamepad pictures"
        );
    }
}

/// A movie the store handed over and our copy of it redrawn in a style.
struct Drawn {
    original: Box<[u8]>,
    style: Style,
    redrawn: &'static [u8],
}

/// Where the store keeps a movie we serve copies of: one per look its own
/// icon classes show (`None`: the title's Xbox pictures), each exporting
/// every look under its alternate classes ([`with_alternates`]).
struct Stored {
    tag: String,
    address: usize,
    len: usize,
    served: Vec<(Option<Style>, &'static [u8])>,
}

/// A served copy of an icon movie, made once for each distinct original and
/// look of its own icon classes.
struct Combined {
    original: Box<[u8]>,
    base: Option<Style>,
    movie: &'static [u8],
}

/// The redrawn movies, one per distinct original and style; icon movies
/// that could not be redrawn in a style; and where the store keeps each
/// original. A redrawn movie is never freed: the title may read it for as
/// long as it runs.
struct Kept {
    drawn: Vec<Drawn>,
    refused: Vec<(Style, Box<[u8]>)>,
    combined: Vec<Combined>,
    stored: Vec<Stored>,
}

/// Held only to look up or change an entry: never across a call into the
/// title, a redraw or a log line.
static KEPT: Mutex<Kept> = Mutex::new(Kept {
    drawn: Vec::new(),
    refused: Vec::new(),
    combined: Vec::new(),
    stored: Vec::new(),
});

fn kept() -> MutexGuard<'static, Kept> {
    KEPT.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Why the hook was not placed.
#[derive(Debug, thiserror::Error)]
pub enum Refused {
    #[error("the pointer does not lead to code of the image")]
    NotATitlePointer,
    #[error("the hook is already placed")]
    AlreadyPlaced,
    #[error(transparent)]
    Slot(#[from] SlotError),
}

/// Replaces the title's movie address pointer with [`movie_address`], which
/// answers each load of the icon movie with it redrawn in the style `pick`
/// gives then, one of `styles`; the title's own movie when `pick` gives
/// none or a style not in `styles`. The pointer is read and checked, and
/// the title's functions kept, before it is written.
///
/// # Safety
///
/// `image` is the mapped and bound image of the build `offsets` belong to,
/// and no title thread runs yet.
pub unsafe fn install(
    image: &LoadedImage,
    offsets: HookOffsets,
    styles: Vec<Style>,
    pick: Pick,
) -> Result<(), Refused> {
    let assign_string = image.code_address(offsets.string_assign.0)?;
    let slot = offsets.movie_address_builder.0;
    // SAFETY: no title thread runs, per the caller.
    let build_address = unsafe { image.read_pointer(slot) }?;
    let builder_offset = build_address
        .checked_sub(image.base())
        .and_then(|offset| u32::try_from(offset).ok())
        .ok_or(Refused::NotATitlePointer)?;
    if image.code_address(builder_offset).is_err() {
        return Err(Refused::NotATitlePointer);
    }
    // SAFETY: both addresses are code of the build the offsets belong to,
    // checked to lie in its code sections, and the types are those
    // functions' arguments.
    let title = unsafe {
        Title {
            build_address: std::mem::transmute::<usize, BuildAddress>(build_address),
            assign_string: std::mem::transmute::<usize, AssignString>(assign_string),
        }
    };
    TITLE.set(title).map_err(|_| Refused::AlreadyPlaced)?;
    CHOICE
        .set(Choice { styles, pick })
        .map_err(|_| Refused::AlreadyPlaced)?;
    let hook: BuildAddress = movie_address;
    // SAFETY: no title thread runs, per the caller.
    unsafe { image.write_pointer(slot, hook as usize) }?;
    // Without the lookup hook, prompts follow the last device used only
    // from the icon movie's next load.
    let lookup = class_lookup as ClassLookup as usize;
    let placed = image.code_address(offsets.class_lookup.0).map_err(|e| e.to_string()).and_then(|at| {
        // SAFETY: the start of the lookup in the build the offsets belong
        // to, whose first bytes are checked against the entry, which holds
        // whole instructions with no relative operand; no title thread
        // runs, per the caller.
        unsafe { larp_loader::detour(at, offsets.class_lookup_entry, &[], lookup, &CLASS_LOOKUP) }
            .map_err(|e| e.to_string())
    });
    if let Err(error) = placed {
        tracing::warn!(%error, "prompts: icons on screen change look only when the icon movie loads again");
    }
    Ok(())
}

/// A movie in memory, as the title's address text names it:
/// `memory:$<address, hex>,<length>,<number>:<tag>`.
#[derive(Debug, PartialEq, Eq)]
struct InMemory<'a> {
    address: usize,
    len: usize,
    tag: &'a str,
}

impl<'a> InMemory<'a> {
    /// `None` when the text names no movie, or one shorter than a movie's
    /// header or larger than this module copies.
    fn parse(text: &'a str) -> Option<Self> {
        let (fields, tag) = text.strip_prefix("memory:$")?.split_once(':')?;
        let mut fields = fields.split(',');
        let address = usize::from_str_radix(fields.next()?, 16).ok()?;
        let len: usize = fields.next()?.parse().ok()?;
        (address != 0 && (gfx::HEADER_BYTES..=LARGEST_MOVIE_BYTES).contains(&len)).then_some(Self {
            address,
            len,
            tag,
        })
    }
}

/// The address text for one of our movies, tagged with the name the movie
/// was asked for by. With the store's own tag in the text instead, the
/// title's screen stayed black (Series 1.0.2.1, measured).
fn address_text(movie: &[u8], name: &str) -> Option<CString> {
    CString::new(format!(
        "memory:${:016X},{},0:darner:{name}",
        movie.as_ptr().addr(),
        movie.len()
    ))
    .ok()
}

/// The text of a UI runtime string, read into a buffer of our own.
struct UiText {
    bytes: [u8; TEXT_BUFFER_BYTES],
    len: usize,
}

impl UiText {
    fn as_str(&self) -> &str {
        self.bytes
            .get(..self.len)
            .and_then(|text| std::str::from_utf8(text).ok())
            .unwrap_or_default()
    }

    /// The text of `string`. `None` when it is empty, does not fit the
    /// buffer with its NUL, or is not UTF-8.
    ///
    /// # Safety
    ///
    /// `string` is a live UI runtime string that no other thread changes.
    unsafe fn read(string: UiString) -> Option<Self> {
        let block = string.0 & !STRING_FLAG_MASK;
        if block == 0 {
            return None;
        }
        let from = block.checked_add(STRING_TEXT_OFFSET_BYTES)? as *const u8;
        let mut text = Self {
            bytes: [0; TEXT_BUFFER_BYTES],
            len: 0,
        };
        for at in 0..TEXT_BUFFER_BYTES {
            // SAFETY: the text ends in a NUL, and the read stops at it.
            let byte = unsafe { from.add(at).read() };
            if byte == 0 {
                text.len = at;
                let valid = std::str::from_utf8(text.bytes.get(..at)?).is_ok();
                return (valid && at > 0).then_some(text);
            }
            *text.bytes.get_mut(at)? = byte;
        }
        None
    }
}

/// A copy of the movie at `memory`; `None` when its header does not name
/// an uncompressed movie of that length.
///
/// # Safety
///
/// `memory` names bytes the title holds readable for this call.
unsafe fn copy_of(memory: &InMemory) -> Option<Box<[u8]>> {
    let from = memory.address as *const u8;
    // SAFETY: the first bytes of the ones the title names; `InMemory`
    // names at least a header's worth.
    let header = unsafe { from.cast::<[u8; gfx::HEADER_BYTES]>().read_unaligned() };
    if !gfx::names_movie(&header, memory.len) {
        return None;
    }
    let mut copy = Vec::with_capacity(memory.len);
    // SAFETY: the title names these bytes, and the copy has room for them;
    // they are copied, since the store reuses its buffer.
    unsafe {
        from.copy_to_nonoverlapping(copy.as_mut_ptr(), memory.len);
        copy.set_len(memory.len);
    }
    Some(copy.into_boxed_slice())
}

/// It is not the icon movie.
struct NotIconMovie;

/// The copy of `original` redrawn in `style`, drawn once for each distinct
/// original and style. `Ok(None)` when the icon movie cannot be drawn in
/// it; an icon movie that cannot be drawn in a style is remembered, and not
/// tried again.
fn redrawn(
    original: &[u8],
    style: Style,
    fonts: &OnceCell<Fonts>,
) -> Result<Option<&'static [u8]>, NotIconMovie> {
    let drawn_before = |kept: &Kept| {
        kept.drawn
            .iter()
            .find(|drawn| drawn.style == style && *drawn.original == *original)
            .map(|drawn| drawn.redrawn)
    };
    let refused_before = |kept: &Kept| {
        kept.refused
            .iter()
            .any(|(refused, movie)| *refused == style && **movie == *original)
    };
    {
        let kept = kept();
        if let Some(redrawn) = drawn_before(&kept) {
            return Ok(Some(redrawn));
        }
        if refused_before(&kept) {
            return Ok(None);
        }
        if kept.drawn.len() >= MOST_DRAWN {
            drop(kept);
            warn_once(Warning::TooManyMovies);
            return Ok(None);
        }
    }
    let glyph = |character| fonts.get_or_init(Fonts::open).glyph(character);
    let warning = match style.redraw(original, &glyph) {
        Ok(drawn) => {
            let drawn = drawn.into_boxed_slice();
            let mut kept = kept();
            if let Some(redrawn) = drawn_before(&kept) {
                return Ok(Some(redrawn));
            }
            let redrawn: &'static [u8] = Box::leak(drawn);
            kept.drawn.push(Drawn {
                original: original.into(),
                style,
                redrawn,
            });
            drop(kept);
            match style {
                Style::KeyCaps => tracing::info!(
                    bytes = redrawn.len(),
                    "prompts: key caps drawn into the icon movie"
                ),
                Style::PlayStation => tracing::info!(
                    bytes = redrawn.len(),
                    "prompts: PlayStation symbols drawn into the icon movie"
                ),
            }
            return Ok(Some(redrawn));
        }
        Err(Refusal::NotIconMovie) => return Err(NotIconMovie),
        Err(Refusal::Unreadable) => Warning::Unreadable,
        Err(Refusal::NothingDrawn) => Warning::NothingDrawn,
    };
    let mut kept = kept();
    if kept.refused.len() < MOST_DRAWN && !refused_before(&kept) {
        kept.refused.push((style, original.into()));
    }
    drop(kept);
    warn_once(warning);
    Ok(None)
}

/// The copy of `original` served when its own icon classes show `base`:
/// that look (`base_movie`) with every look of `looks` exported under its
/// alternate classes; made once for each distinct original and base.
/// `base_movie` itself when that cannot be made, or the cache is full.
fn combined(
    original: &[u8],
    base: Option<Style>,
    base_movie: &'static [u8],
    looks: &[(Option<Style>, &[u8])],
    driving: &OnceCell<Option<Vec<u8>>>,
    fonts: &OnceCell<Fonts>,
) -> &'static [u8] {
    let made_before = |kept: &Kept| {
        kept.combined
            .iter()
            .find(|made| made.base == base && *made.original == *original)
            .map(|made| made.movie)
    };
    {
        let kept = kept();
        if let Some(movie) = made_before(&kept) {
            return movie;
        }
        if kept.combined.len() >= MOST_DRAWN * 3 {
            return base_movie;
        }
    }
    // Prepare the five extra driving caps once, shared by the combined
    // movies. On a cache hit no font is opened and no movie is redrawn.
    let driving = driving.get_or_init(|| {
        let bound = super::DRIVING_KEYS.get()?;
        if !looks.iter().any(|(style, _)| *style == Some(Style::KeyCaps)) {
            return None;
        }
        let glyph = |character| fonts.get_or_init(Fonts::open).glyph(character);
        super::draw_key_caps(original, &glyph, &|controls| {
            super::labels_for(Some(bound), controls)
        }).ok()
    });
    let (movie, exported) = match with_alternates(base_movie, looks, driving.as_deref()) {
        Ok(made) => made,
        Err(_) => {
            warn_once(Warning::NoAlternates);
            return base_movie;
        }
    };
    let mut kept = kept();
    if let Some(movie) = made_before(&kept) {
        return movie;
    }
    let movie: &'static [u8] = Box::leak(movie.into_boxed_slice());
    kept.combined.push(Combined {
        original: original.into(),
        base,
        movie,
    });
    drop(kept);
    note_exported(&exported);
    tracing::info!(
        bytes = movie.len(),
        "prompts: the icon movie carries every look, for the prompts to follow the last device used"
    );
    movie
}

/// Keeps the copies served of the movie at `memory` when it is the icon
/// movie (one per look of [`styles`] that could be drawn, and the title's
/// own), and forgets what the store kept under its tag before.
///
/// # Safety
///
/// `memory` names bytes the title holds readable for this call.
unsafe fn keep(memory: &InMemory) {
    // SAFETY: forwarded from the caller.
    let original = unsafe { copy_of(memory) };
    let fonts = OnceCell::new();
    let mut served: Vec<(Option<Style>, &'static [u8])> = Vec::new();
    if let Some(original) = &original {
        let mut redrawn: Vec<(Style, &'static [u8])> = Vec::new();
        for &style in styles() {
            match self::redrawn(original, style, &fonts) {
                Ok(Some(copy)) => redrawn.push((style, copy)),
                Ok(None) => {}
                // No other style makes it the icon movie.
                Err(NotIconMovie) => break,
            }
        }
        if !redrawn.is_empty() {
            let own: &'static [u8] = own_movie(original);
            let mut looks: Vec<(Option<Style>, &'static [u8])> = vec![(None, own)];
            looks.extend(redrawn.iter().map(|&(style, movie)| (Some(style), movie)));
            let driving = OnceCell::new();
            for &(base, base_movie) in &looks {
                served.push((base, combined(original, base, base_movie, &looks, &driving, &fonts)));
            }
        }
    }
    let mut kept = kept();
    kept.stored.retain(|stored| stored.tag != memory.tag);
    if served.is_empty() {
        return;
    }
    if kept.stored.len() >= MOST_STORED {
        kept.stored.remove(0);
    }
    kept.stored.push(Stored {
        tag: memory.tag.to_owned(),
        address: memory.address,
        len: memory.len,
        served,
    });
}

/// The title's own icon movie, kept for as long as it runs: once for each
/// distinct movie.
fn own_movie(original: &[u8]) -> &'static [u8] {
    static OWN: Mutex<Vec<&'static [u8]>> = Mutex::new(Vec::new());
    let mut own = OWN.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(&movie) = own.iter().find(|&&movie| movie == original) {
        return movie;
    }
    let movie: &'static [u8] = Box::leak(original.into());
    if own.len() < MOST_DRAWN {
        own.push(movie);
    }
    movie
}

/// The copies served of the movie the store keeps at `memory`, one per look
/// of its own icon classes.
fn served(memory: &InMemory) -> Option<Vec<(Option<Style>, &'static [u8])>> {
    kept()
        .stored
        .iter()
        .find(|stored| {
            stored.tag == memory.tag && stored.address == memory.address && stored.len == memory.len
        })
        .map(|stored| stored.served.clone())
}

/// Answers a movie that loads the icon movie by name with our copy whose
/// own icon classes show the look picked now (the title's Xbox pictures
/// when the look picked was not drawn).
fn serve(title: &Title, out: *mut UiString, name: UiString, memory: &InMemory) {
    let Some(copies) = served(memory) else {
        return;
    };
    let picked = pick();
    let Some(&(style, movie)) = copies
        .iter()
        .find(|(base, _)| *base == picked)
        .or_else(|| copies.iter().find(|(base, _)| base.is_none()))
    else {
        return;
    };
    // SAFETY: the name in the caller's record, owned by the caller.
    let Some(text) =
        unsafe { UiText::read(name) }.and_then(|name| address_text(movie, name.as_str()))
    else {
        return;
    };
    // SAFETY: the title's own string assignment on the answer string, the
    // way the title's function has just assigned it; the text is copied.
    unsafe { (title.assign_string)(out, text.as_ptr()) };
    log_choice(style);
}

/// The title's movie address function, with the icon movie's address
/// replaced by our copy's.
///
/// The UI runtime calls it from any thread that loads a movie. It takes the
/// [`KEPT`] lock to look up or change an entry, and redraws a movie the
/// store hands over outside it.
extern "system" fn movie_address(this: *mut c_void, out: *mut UiString, location: *const Location) {
    let Some(title) = TITLE.get() else {
        return;
    };
    // SAFETY: the title's own function with the title's own arguments.
    unsafe { (title.build_address)(this, out, location) };
    if out.is_null() || location.is_null() {
        return;
    }
    // SAFETY: the caller's record and its answer string, which the caller
    // owns for this call.
    let (Location { kind, name }, answer) =
        unsafe { (location.read_unaligned(), out.read_unaligned()) };
    let Ok(request) = Request::try_from(kind) else {
        return;
    };
    // SAFETY: the answer the title has just assigned, owned by the caller.
    let Some(answer) = (unsafe { UiText::read(answer) }) else {
        return;
    };
    let Some(memory) = InMemory::parse(answer.as_str()) else {
        return;
    };
    match request {
        // SAFETY: the store has just read the movie into the bytes it names.
        Request::HandedOver => unsafe { keep(&memory) },
        Request::LoadedByAMovie => serve(title, out, name, &memory),
    }
}

/// Which icon numbers each look ([`look_index`]) is exported under in every
/// icon movie served, as bits; none until one is made.
static EXPORTED: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

fn look_index(style: Option<Style>) -> usize {
    match style {
        None => 0,
        Some(Style::KeyCaps) => 1,
        Some(Style::PlayStation) => 2,
    }
}

fn note_exported(exported: &[Exported]) {
    for look in exported {
        EXPORTED[look_index(look.style)].fetch_or(look.numbers, Ordering::Relaxed);
    }
}

/// The live class name of each icon number, made once.
fn live_names() -> &'static [Box<[u8]>] {
    static NAMES: OnceLock<Vec<Box<[u8]>>> = OnceLock::new();
    NAMES.get_or_init(|| {
        (0..u64::BITS)
            .map(|number| icon_class(LIVE_PLATFORM, number).into_boxed_slice())
            .collect()
    })
}

/// The class to look up in place of `name`: an icon class of the title's
/// becomes that icon's live class, which shows every look, when every icon
/// movie served exports it; the live icons' probe becomes the marker of the
/// look picked now.
fn redirected(name: &[u8]) -> Option<&'static [u8]> {
    if name == LOOK_PROBE {
        return Some(LOOK_MARKERS[look_index(pick())]);
    }
    if let Some(number) = super::cap_number(name) {
        let marker = match pick() {
            Some(Style::KeyCaps) => super::KeyCapLayout(super::KEY_CAPS.load(Ordering::Relaxed)).marker(number),
            controller => look_index(controller),
        };
        return Some(LOOK_MARKERS[marker]);
    }
    name.strip_prefix(ICON_CLASS)?;
    let number = icon_number(name).filter(|&number| number < u64::BITS)?;
    let exported = EXPORTED.iter().fold(0, |all, look| all | look.load(Ordering::Relaxed));
    if exported & (1 << number) == 0 {
        return None;
    }
    live_names().get(usize::try_from(number).ok()?).map(|name| &**name)
}

/// `ApplicationDomain.getDefinition` as it was.
static CLASS_LOOKUP: AtomicUsize = AtomicUsize::new(0);

type ClassLookup = unsafe extern "system" fn(usize, usize, *mut u32, *const u8, u32);

/// A UI runtime value, as the lookup answers: its kind in the low 5 bits of
/// the first word, an object's pointer at +0x10.
const VALUE_KIND_MASK: u32 = 0x1F;
const VALUE_OBJECT: u32 = 0xC;
const VALUE_OBJECT_OFFSET_WORDS: usize = 4;

/// Whether the lookup's answer at `out` is a class it found: an object
/// with a pointer. Anything else (a null object, another kind of value)
/// counts as not found.
///
/// # Safety
/// `out` is null or points at a value of at least
/// `VALUE_OBJECT_OFFSET_WORDS + 2` words.
unsafe fn holds_object(out: *const u32) -> bool {
    !out.is_null()
        // SAFETY: a value of the caller's, readable as above.
        && unsafe {
            *out & VALUE_KIND_MASK == VALUE_OBJECT
                && out.add(VALUE_OBJECT_OFFSET_WORDS).cast::<usize>().read_unaligned() != 0
        }
}

/// In place of the UI runtime's `ApplicationDomain.getDefinition(name)`:
/// an icon class of the title's is looked up as the look picked now
/// ([`redirected`]); the title's own name when that lookup does not answer
/// with a class ([`holds_object`]), as for a movie we did not serve.
unsafe extern "system" fn class_lookup(vm: usize, domain: usize, out: *mut u32, name: *const u8, len: u32) {
    // SAFETY: the function as it was, same signature.
    let original: ClassLookup = unsafe { std::mem::transmute(CLASS_LOOKUP.load(Ordering::Acquire)) };
    let asked = (!out.is_null() && !name.is_null() && len > 0 && len <= 256)
        // SAFETY: the caller's string data, `len` bytes long, alive for the call.
        .then(|| unsafe { std::slice::from_raw_parts(name, len as usize) });
    if let Some(alternate) = asked.and_then(redirected) {
        // SAFETY: the title's arguments, with a name of ours that lives as
        // long as the process.
        unsafe { original(vm, domain, out, alternate.as_ptr(), alternate.len() as u32) };
        // SAFETY: `out` is not null, and the lookup has just written its
        // answer value there.
        if unsafe { holds_object(out) } {
            return;
        }
    }
    // SAFETY: the title's own call.
    unsafe { original(vm, domain, out, name, len) }
}

#[cfg(test)]
mod tests;
