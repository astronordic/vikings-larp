use crate::host::FastMap;

/// A descriptor's last write of an object.
#[derive(Clone, Copy)]
pub(super) struct Shown {
    pub(super) object: usize,
    pub(super) by: &'static str,
    pub(super) frame: u64,
}

/// A descriptor that shows a destroyed object.
pub(super) struct Stale {
    pub(super) shape: std::sync::Arc<str>,
    pub(super) by: &'static str,
    /// The frames of the write and of the object's end.
    pub(super) frames: [u64; 2],
    /// Whether a list that names it was said.
    pub(super) said: bool,
}

/// A host view heap's slots, for a descriptor's place: its first
/// handle, the handles' step, and where its title slots, its lists'
/// single slots and its staged views end.
#[derive(Clone, Copy)]
pub(super) struct Heap {
    pub(super) cpu: usize,
    pub(super) step: usize,
    pub(super) ends: [u32; 3],
}

/// Which part of a heap a descriptor is in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Region {
    Title,
    Single,
    Staged,
}

impl Region {
    fn name(self) -> &'static str {
        match self {
            Region::Title => "a title slot",
            Region::Single => "a single slot of a list's",
            Region::Staged => "a staged view's slot",
        }
    }
}

/// What a write did to the record.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Wrote {
    /// The descriptor showed a destroyed object until now.
    pub(super) rewrote_stale: bool,
    /// The object's first descriptor (its end is to be told).
    pub(super) first: bool,
}

#[derive(Default)]
pub(super) struct Record {
    /// By descriptor handle.
    pub(super) shown: FastMap<usize, Shown>,
    /// By object, from its first write into a descriptor to its end:
    /// the descriptors that show it now.
    pub(super) objects: FastMap<usize, u32>,
    pub(super) stale: FastMap<usize, Stale>,
    pub(super) heaps: Vec<Heap>,
}

/// The slot index and region of the descriptor at `at`, if it is in one
/// of `heaps`.
pub(super) fn locate(heaps: &[Heap], at: usize) -> Option<(u32, Region)> {
    heaps.iter().find_map(|h| {
        let index = at.checked_sub(h.cpu)? / h.step.max(1);
        if index as u64 >= u64::from(h.ends[2]) {
            return None;
        }
        let index = index as u32;
        let region = match index {
            i if i < h.ends[0] => Region::Title,
            i if i < h.ends[1] => Region::Single,
            _ => Region::Staged,
        };
        Some((index, region))
    })
}

/// Where the descriptor at `at` is.
pub(super) fn place(heaps: &[Heap], at: usize) -> String {
    match locate(heaps, at) {
        Some((index, region)) => format!("slot {index} ({})", region.name()),
        None => format!("a descriptor of another heap at {at:#x}"),
    }
}

impl Record {
    /// A host view heap was made (see `on::heap`). Returns the stale
    /// descriptors left.
    pub(super) fn heap(&mut self, cpu: usize, step: u32, ends: [u32; 3]) -> usize {
        let range = cpu..cpu + step as usize * ends[2] as usize;
        let Record { shown, objects, stale, heaps } = self;
        shown.retain(|at, s| {
            let out = !range.contains(at);
            if !out && let Some(n) = objects.get_mut(&s.object) {
                *n = n.saturating_sub(1);
            }
            out
        });
        stale.retain(|at, _| !range.contains(at));
        heaps.retain(|h| !range.contains(&h.cpu));
        heaps.push(Heap { cpu, step: step as usize, ends });
        stale.len()
    }

    /// The descriptor at `at` now shows the object `raw` (0: none).
    pub(super) fn wrote(&mut self, at: usize, raw: usize, by: &'static str, frame: u64) -> Wrote {
        let rewrote_stale = self.stale.remove(&at).is_some();
        let mut wrote = Wrote { rewrote_stale, first: false };
        let old = if raw == 0 { self.shown.remove(&at) } else { self.shown.insert(at, Shown { object: raw, by, frame }) };
        if old.is_some_and(|o| o.object == raw) {
            return wrote;
        }
        if let Some(n) = old.and_then(|o| self.objects.get_mut(&o.object)) {
            *n = n.saturating_sub(1);
        }
        if raw == 0 {
            return wrote;
        }
        match self.objects.get_mut(&raw) {
            Some(n) => *n += 1,
            None => {
                self.objects.insert(raw, 1);
                wrote.first = true;
            }
        }
        wrote
    }

    /// The lists that showed `object` in their single slots have all
    /// run: those records end. Returns how many did.
    pub(super) fn lists_done_with(&mut self, object: usize) -> usize {
        let Some(count) = self.objects.get(&object).copied() else {
            return 0;
        };
        if count == 0 {
            return 0;
        }
        let Record { shown, objects, heaps, .. } = self;
        let before = shown.len();
        shown.retain(|&at, s| {
            s.object != object || !matches!(locate(heaps, at), Some((_, Region::Single)))
        });
        let ended = before - shown.len();
        if let Some(n) = objects.get_mut(&object) {
            *n = n.saturating_sub(ended as u32);
        }
        ended
    }

    /// The host destroyed `object` (`shape`): the descriptors that show
    /// it become stale; their places, for the error line. `None` if no
    /// descriptor showed it.
    pub(super) fn gone(&mut self, object: usize, shape: &str, frame: u64) -> Option<Vec<String>> {
        if self.objects.remove(&object).is_none_or(|n| n == 0) {
            return None;
        }
        let at: Vec<(usize, Shown)> =
            self.shown.iter().filter(|(_, s)| s.object == object).map(|(&at, &s)| (at, s)).collect();
        if at.is_empty() {
            return None;
        }
        let shape: std::sync::Arc<str> = shape.into();
        let mut said = Vec::with_capacity(at.len());
        for (at, s) in at {
            self.shown.remove(&at);
            said.push(format!("{}, written {} in frame {}", place(&self.heaps, at), s.by, s.frame));
            self.stale.insert(at, Stale { shape: shape.clone(), by: s.by, frames: [s.frame, frame], said: false });
        }
        Some(said)
    }
}
