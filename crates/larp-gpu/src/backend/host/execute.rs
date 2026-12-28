//! `Host`: running lists on the queues, in their order.

use super::*;

impl Host {
    /// Tests: runs closed lists, waits for them (`execute` is synchronous)
    /// and checks the device stayed live.
    #[cfg(test)]
    pub(crate) fn wait_for_t4_test(&self, runs: &[&HostList]) {
        self.execute(runs);
        // SAFETY: a plain query of this host's device.
        unsafe { self.device.GetDeviceRemovedReason() }.expect("test device stayed live");
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        let _ = self.submit(runs, false, false, crate::queues::GRAPHICS, [0; 2], false, None, None);
    }

    /// A value through which this queue is known complete. Always query
    /// the driver if the cached lower bound cannot resolve the target.
    pub(super) fn completed_through(&self, queue: usize, target: u64) -> u64 {
        // SAFETY: a plain query of this host's live, private queue fence.
        self.completed[queue].through(target, || unsafe { self.fences[queue].GetCompletedValue() })
    }

    /// Host queue `queue` runs nothing sent to it from here on before the
    /// other queue has run what is signalled on its fence up to `value` (a
    /// value signalled already): a wait on the queue, unless it was told
    /// to wait for that much before. Counted for `why` (a `WHY_` place of
    /// `crate::queues`) if a wait was put on the queue. Taken under the
    /// lock of [`Host::waited`], so that whatever any thread sends to the
    /// queue after it returns is behind the wait.
    pub(super) fn order(&self, queue: usize, value: u64, why: usize) -> bool {
        if value == 0 {
            return false;
        }
        let mut waited = self.waited.lock().unwrap_or_else(|e| e.into_inner());
        if value <= waited[queue] || self.completed_through(crate::queues::other(queue), value) >= value {
            return false;
        }
        // SAFETY: our queue and the other queue's fence, at a value whose
        // signal is on that queue.
        if let Err(e) = unsafe { self.queues[queue].Wait(&self.fences[crate::queues::other(queue)], value) } {
            fail(format_args!("a host queue could not be told to wait for the other ({e})"));
        }
        waited[queue] = value;
        if fence_paths() {
            self.copy_waited.lock().unwrap_or_else(|e| e.into_inner()).inherit(queue, value);
        }
        crate::queues::waited(queue, why);
        crate::cardzones::behind(queue, crate::cardzones::WAIT_OTHER);
        // For the card's clock: the queue stands at this wait once what
        // was sent to it so far has run, until the other reaches `value`.
        if let Some(clock) = self.card_clock() {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            let before = state.sent[queue].clone();
            state.waits[queue].push_back((before, value));
            drop(state);
            clock.waits[queue].notify_one();
        }
        true
    }

    /// What host queue `queue`'s clock reads now, the clock its lists'
    /// timestamps are taken from, and its ticks a second.
    pub(crate) fn queue_clock(&self, queue: usize) -> Option<(u64, u64)> {
        let (mut card, mut ours) = (0, 0);
        // SAFETY: plain queries of our queue.
        unsafe {
            self.queues[queue].GetClockCalibration(&mut card, &mut ours).ok()?;
            Some((card, self.queues[queue].GetTimestampFrequency().ok()?))
        }
    }

    /// Signals host queue `queue`'s fence behind what was sent to it: the
    /// value (`submitted` is the submission lock's).
    pub(super) fn signal(&self, submitted: &mut [u64; 2], queue: usize) -> windows::core::Result<u64> {
        submitted[queue] += 1;
        let value = submitted[queue];
        // Under the lock of the copy waits ([`Host::behind_copies`]): what
        // they cover is what is ahead of this signal on the queue.
        let mut dependencies = fence_paths().then(|| self.copy_waited.lock().unwrap_or_else(|e| e.into_inner()));
        // SAFETY: our queue and its fence.
        unsafe { self.queues[queue].Signal(&self.fences[queue], value) }?;
        if let Some(deps) = dependencies.as_mut() {
            deps.publish(queue, value);
        }
        drop(dependencies);
        self.signalled[queue].store(value, Ordering::Release);
        Ok(value)
    }

    /// Sends a submission's `lists` to host queue `queue` and signals its
    /// fence behind them: the value. Counted as sent beside the other
    /// queue's work where that queue has work the card may still run that
    /// this one was not told to wait for (diagnostics).
    pub(super) fn send_lists(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
        last_cut: Option<&mut CutExecuted>,
    ) -> windows::core::Result<u64> {
        // (None where every list of the submission was left out: then only
        // the signal is sent.)
        if !lists.is_empty() {
            crate::residency::gate(&self.queues[queue], Some(queue));
            crate::cardzones::sending(self, queue);
            let lists = typed_for_queue(queue, lists);
            // SAFETY: closed lists and our queue, each of its type.
            if !lists.is_empty() {
                unsafe { self.queues[queue].ExecuteCommandLists(&lists) };
            }
        }
        // Even a final signal-only group means all native lists have been
        // handed off. Neither the fence nor the CPU wait reads title bytes.
        if let Some(cut) = last_cut {
            cut.fire();
        }
        #[cfg(feature = "diagnostics")]
        {
            let other = crate::queues::other(queue);
            let waited = self.waited.lock().unwrap_or_else(|e| e.into_inner())[queue];
            let latest = self.signalled[other].load(Ordering::Acquire);
            crate::queues::sent(queue, latest > waited && self.completed_through(other, latest) < latest);
        }
        #[cfg(not(feature = "diagnostics"))]
        crate::queues::sent(queue, false);
        self.signal(submitted, queue)
    }

    /// [`Host::send_lists`] in groups: `lists` up to each of `ends` (places
    /// in `lists`, rising, each below its length) go to the queue with the
    /// fence signalled behind them, then the rest as `send_lists` sends
    /// them. The fence values behind the groups that `ends` closes, in
    /// order, and the value behind the last. A group's signal is reached
    /// once the card has run everything sent to the queue up to it: the
    /// mark from which a bottom-of-pipe write at the end of its last list
    /// counts ([`late_met`]).
    pub(super) fn send_groups(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
        ends: &[usize],
        cut: &mut CutExecuted,
    ) -> windows::core::Result<(Vec<u64>, u64)> {
        let actions = plan_group_actions(ends);
        let mut marks = Vec::with_capacity(ends.len());
        let mut start = 0;
        for action in actions {
            match action {
                GroupAction::ExecuteAndSignal(a, b) => {
                    crate::residency::gate(&self.queues[queue], Some(queue));
                    crate::cardzones::sending(self, queue);
                    let group = typed_for_queue(queue, &lists[a..b]);
                    // SAFETY: closed lists and our queue, each of its type.
                    if !group.is_empty() {
                        unsafe { self.queues[queue].ExecuteCommandLists(&group) };
                    }
                    marks.push(self.signal(submitted, queue)?);
                    crate::queues::marked(queue);
                    start = b;
                }
                GroupAction::ReusePreviousMark => {
                    let prev = *marks.last().expect("ReusePreviousMark follows a prior mark");
                    marks.push(prev);
                }
                GroupAction::SignalEmpty => {
                    marks.push(self.signal(submitted, queue)?);
                    crate::queues::marked(queue);
                }
            }
        }
        let last = self.send_lists(submitted, queue, &lists[start..], Some(cut))?;
        Ok((marks, last))
    }

    /// Probe once before building a Touch. Only signals above the returned
    /// value can need ordering. Under the submission lock no new signal can
    /// appear, and order() rechecks completion before issuing a GPU wait.
    pub(super) fn flight_floor(&self, of: usize, floor: u64) -> Option<u64> {
        let latest = self.signalled[of].load(Ordering::Acquire);
        if latest <= floor {
            return None;
        }
        let floor = floor.max(self.completed_through(of, latest));
        (latest > floor).then_some(floor)
    }

    /// The flights of host queue `of` the card may still be running whose
    /// fence value is above `floor`, oldest first, each with what it
    /// touches (`None`: not known), given to `f` under the line's lock,
    /// with the value of `of`'s fence the other queue was told to wait for
    /// so far ([`Host::order`]). `None` if there are none.
    pub(super) fn flights<R>(&self, of: usize, floor: u64, f: impl FnOnce(&[(u64, Option<&Touch>)], u64) -> R) -> Option<R> {
        self.flights_above(of, self.flight_floor(of, floor)?, f)
    }

    pub(super) fn flights_above<R>(&self, of: usize, floor: u64, f: impl FnOnce(&[(u64, Option<&Touch>)], u64) -> R) -> Option<R> {
        let waited = self.waited.lock().unwrap_or_else(|e| e.into_inner())[crate::queues::other(of)];
        let line = line();
        let flights: smallvec::SmallVec<[(u64, Option<&Touch>); 8]> = line
            .line
            .iter()
            .filter_map(|item| match item {
                Late::Run(flight) if flight.queue == of && flight.fence > floor => Some((flight.fence, flight.touch_ref())),
                _ => None,
            })
            .collect();
        if flights.is_empty() {
            return None;
        }
        Some(f(&flights, waited))
    }

    /// New destinations and simultaneous reads have no previous compute
    /// users to wait for. Future compute must still wait for these uploads.
    pub(super) fn texture_upload(&self, kind: usize, conflict: bool) {
        static OVERLAP: OnceLock<bool> = OnceLock::new();
        if conflict || !*OVERLAP.get_or_init(|| crate::optimization("LARP_UPLOAD_OVERLAP")) {
            self.graphics_send(kind, |_| false);
        } else {
            self.sends_made.store(true, Ordering::Relaxed);
        }
    }

    /// Before a potentially aliasing send to the graphics queue (readbacks,
    /// textures, tile unmaps, copies on the card): behind every compute
    /// flight in the air, as what the title's shaders read through views
    /// picked from a heap is not tracked. Counted as a send if `touches`
    /// says a flight names what it writes, else as could not tell, by the
    /// send's `kind` (a `SEND_` place of `crate::queues`). The send is
    /// marked for the compute queue's lists ([`Host::sends_signal`]).
    pub(super) fn graphics_send(&self, kind: usize, touches: impl Fn(&Touch) -> bool) {
        self.sends_made.store(true, Ordering::Relaxed);
        let decided = self.flights(crate::queues::COMPUTE, 0, |flights, waited| {
            let live = |fence| fence > waited;
            let latest = flights.iter().rev().find(|f| live(f.0))?.0;
            Some((latest, flights.iter().any(|(fence, t)| live(*fence) && t.is_none_or(&touches))))
        });
        if let Some(Some((latest, named))) = decided {
            let why = if named { crate::queues::WHY_SEND } else { crate::queues::WHY_UNTOLD };
            if self.order(crate::queues::GRAPHICS, latest, why) && !named {
                crate::queues::untold_send(kind);
            }
        }
    }

    /// After a submission's sends to the graphics queue (if it made any):
    /// the graphics queue's fence is signalled behind them, and the value is
    /// what every compute queue submission from here on goes behind
    /// ([`Host::compute_lists`]), whatever ran on the graphics queue after
    /// it.
    pub(super) fn sends_signal(&self, submitted: &mut [u64; 2], late: bool) {
        if !self.sends_made.swap(false, Ordering::Relaxed) || !late {
            return;
        }
        match self.signal(submitted, crate::queues::GRAPHICS) {
            Ok(value) => {
                self.card_sent_at(crate::queues::GRAPHICS, value);
                self.sends_at.store(value, Ordering::Release);
            }
            Err(e) => fail(format_args!("the sends to the graphics queue could not be followed by a signal ({e})")),
        }
    }

    pub(crate) fn tiles_after_copies(&self) -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let setting = std::env::var("LARP_TILES_AFTER_COPIES").ok();
            new_tiles_after_copies(setting.as_deref())
        })
    }

    /// Tile mappings of reserved resources (`crate::sparse`, `crate::poolheap`)
    /// go to graphics ahead of the submission's lists: `send` puts them on
    /// the queue it is given. With `unmaps` (mappings taken out) the queue
    /// goes behind every copy-queue write sent so far and every compute
    /// flight ([`Host::behind_copies`], [`Host::graphics_send`]): a list
    /// that holds nothing of the tiles may still read or write them there.
    /// Even a new mapping can race a copy to another chunk of the same
    /// resource (D3D12 message 1047): `LARP_TILES_AFTER_COPIES=1` orders
    /// new mappings as well.
    /// Under the submission lock, publish prior copies before the graphics
    /// wait. Only after the mapping can a later copy wait on its tile fence.
    /// Every compute submission goes behind the send ([`Host::sends_signal`]).
    pub(crate) fn tiles_send(&self, unmaps: bool, send: impl FnOnce(&ID3D12CommandQueue)) {
        if unmaps || self.tiles_after_copies() {
            self.behind_copies(crate::queues::GRAPHICS);
        }
        if unmaps {
            self.graphics_send(crate::queues::SEND_TILES, |_| false);
        } else {
            self.sends_made.store(true, Ordering::Relaxed);
        }
        crate::submitzones::host(|| send(&self.queues[crate::queues::GRAPHICS]));
    }

    /// A send updated tile mappings of the pieces' buffers on the graphics queue
    /// (`crate::sparse::send`, under the submission lock): a fence of
    /// their own is signalled behind them there, for the copy queue
    /// ([`Host::copies_behind_tiles`]). The queues' own fences are left to
    /// the submissions.
    pub(crate) fn geometry_tiles_sent(&self) {
        let value = self.tiles_sent.load(Ordering::Relaxed) + 1;
        // SAFETY: our queue and a fence of ours.
        if let Err(e) = unsafe { self.queues[crate::queues::GRAPHICS].Signal(&self.tiles_fence, value) } {
            fail(format_args!("the tile mappings' fence could not be signalled on the graphics queue ({e})"));
        }
        self.tiles_sent.store(value, Ordering::Relaxed);
    }

    /// The copy queue runs nothing sent to it from here on before the
    /// graphics queue has applied the signalled tile changes to the pieces'
    /// buffers: a wait on the copy queue for the mappings' fence,
    /// unless it waits for that much already or the fence has reached it.
    /// Under the submission lock, as the sends are. No queue waits for
    /// what is sent after its own wait: the fence's signal is on the
    /// graphics queue before this wait is on the copy queue, and a host
    /// queue's wait for the copy queue ([`Host::behind_copies`]) is for a
    /// signal the copy queue got before or gets behind this.
    pub(super) fn copies_behind_tiles(&self) {
        let value = self.tiles_sent.load(Ordering::Relaxed);
        if value <= self.tiles_waited.load(Ordering::Relaxed) {
            return;
        }
        self.tiles_waited.store(value, Ordering::Relaxed);
        // SAFETY: a plain query.
        if unsafe { self.tiles_fence.GetCompletedValue() } >= value {
            return;
        }
        // SAFETY: our queue and a fence of ours, at a value whose signal is
        // on the graphics queue.
        if let Err(e) = unsafe { self.copy_queue.Wait(&self.tiles_fence, value) } {
            fail(format_args!("the copy queue could not be told to wait for the tile mappings ({e})"));
        }
        crate::pieces::copies_waited();
    }

    /// The title's waits put a submission to host queue `queue` behind the
    /// flights `after` names (per host queue, [`Host::execute_late`]): the
    /// other queue's fence value its work is behind by the title's waits,
    /// this one's or an earlier one's on the same queue. What is above it
    /// on the other queue the title left unordered against this submission.
    pub(super) fn title_ordered(&self, queue: usize, after: [u64; 2]) -> u64 {
        let other = after[crate::queues::other(queue)];
        self.ordered[queue].fetch_max(other, Ordering::AcqRel).max(other)
    }

    // Both dependencies use the same fence. The earlier wait adds no ordering.
    pub(super) fn list_wait(shared: u64, untold: Option<(u64, [u32; 2])>) -> (u64, usize) {
        match untold {
            Some((latest, _)) if latest > shared => (latest, crate::queues::WHY_UNTOLD),
            _ => (shared, crate::queues::WHY_SHARED),
        }
    }

    /// Before a graphics queue submission's lists (what they touch `g`) go
    /// to the card: behind each compute flight in the air they share
    /// something with ([`meet`]), behind every compute flight if the
    /// layer takes a texture a flight may read through a view picked from
    /// a heap to a copy layout ([`untold`]), and behind a compute flight
    /// whose copy back takes a texture to a copy layout that the lists may
    /// reach so ([`bracketed`]). `floor` is the compute queue's fence value
    /// the title's waits put them behind ([`Host::title_ordered`]).
    pub(super) fn graphics_lists(&self, g: &Touch, floor: u64, above: u64) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let Some((shared, untold)) =
            self.flights_above(COMPUTE, above, |flights, waited| across(GRAPHICS, g, flights, waited, floor))
        else {
            return;
        };
        let (value, why) = Self::list_wait(shared, untold);
        let waited = self.order(GRAPHICS, value, why) && why == crate::queues::WHY_UNTOLD;
        if let Some((_, found)) = untold {
            crate::queues::untold_textures(GRAPHICS, found, waited);
        }
    }

    /// Before a compute queue submission's lists (what they touch `c`) go
    /// to the card: behind what they need of the graphics queue, and no
    /// more. One wait, for the furthest of
    /// - `title`, the graphics queue's fence value behind the list that
    ///   ends at the bottom-of-pipe write that met the title's value waits
    ///   before them (the flight's own if the write did not end its list);
    /// - with `setup` (a title list with a wait for earlier work), all sent
    ///   to the graphics queue so far;
    /// - the layer's last sends ([`Host::sends_signal`]): its own, or an
    ///   earlier submission's;
    /// - each graphics flight in the air they share something with
    ///   ([`meet`]), every one if the layer takes a texture a flight may
    ///   read through a view picked from a heap to a copy layout
    ///   ([`untold`]), and one whose copy back takes a texture to a copy
    ///   layout that the lists may reach so ([`bracketed`]);
    ///
    /// counted for the reason that asked the furthest (the title's first on
    /// a tie, then a setup list's, the sends', what both touch). `floor` is
    /// the graphics queue's fence value the title's waits put them behind
    /// ([`Host::title_ordered`]).
    pub(super) fn compute_lists(&self, c: &Touch, title: u64, floor: u64, setup: bool, above: u64) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let mut need = (title, crate::queues::WHY_TITLE);
        let mut raise = |value: u64, why: usize| {
            if value > need.0 {
                need = (value, why);
            }
        };
        if setup {
            raise(self.signalled[GRAPHICS].load(Ordering::Acquire), crate::queues::WHY_SETUP);
        }
        raise(self.sends_at.load(Ordering::Acquire), crate::queues::WHY_SEND);
        let mut found = [0; 2];
        if let Some((shared, untold)) = self.flights_above(GRAPHICS, above, |flights, waited| {
            across(COMPUTE, c, flights, waited, floor)
        }) {
            let (value, why) = Self::list_wait(shared, untold);
            raise(value, why);
            if let Some((_, textures)) = untold {
                found = textures;
            }
        }
        let (value, why) = need;
        let waited = self.order(COMPUTE, value, why) && why == crate::queues::WHY_UNTOLD;
        if found != [0; 2] {
            crate::queues::untold_textures(COMPUTE, found, waited);
        }
    }

    /// Fast path for [`Host::compute_lists`] when [`Host::flight_floor`] saw
    /// no graphics flights above `floor`, avoiding building a [`Touch`].
    pub(super) fn compute_lists_no_flights(&self, title: u64, setup: bool) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let mut need = (title, crate::queues::WHY_TITLE);
        let mut raise = |value: u64, why: usize| {
            if value > need.0 {
                need = (value, why);
            }
        };
        if setup {
            raise(self.signalled[GRAPHICS].load(Ordering::Acquire), crate::queues::WHY_SETUP);
        }
        raise(self.sends_at.load(Ordering::Acquire), crate::queues::WHY_SEND);
        self.order(COMPUTE, need.0, need.1);
    }

    /// A compute queue submission's lists go behind the relay's last fetch
    /// of card copies' pieces on the graphics queue ([`RELAY_FETCH`]), if
    /// the card has not run it: a wait on the relay's own fence. Called
    /// with [`QUEUE_ORDER`] held up to the lists' `ExecuteCommandLists`, so
    /// that a fetch is either behind them (it waits for every compute flight
    /// sent before it) or ahead of them. (Not in the card's clock's waits:
    /// the compute queue counts as running while it stands there.)
    pub(super) fn behind_fetch(&self) {
        let mark = {
            let mut mark = RELAY_FETCH.lock().unwrap_or_else(|e| e.into_inner());
            match mark.as_mut() {
                Some(m) if m.told < m.value => {
                    m.told = m.value;
                    Some((m.fence.clone(), m.value))
                }
                _ => None,
            }
        };
        let Some((fence, value)) = mark else { return };
        // SAFETY: a plain query.
        if unsafe { fence.GetCompletedValue() } >= value {
            return;
        }
        // SAFETY: our queue and the relay's fence, at a value whose signal
        // is on the graphics queue.
        if let Err(e) = unsafe { self.queues[crate::queues::COMPUTE].Wait(&fence, value) } {
            fail(format_args!("the compute queue could not be told to wait for the relay's fetch ({e})"));
        }
        crate::queues::waited(crate::queues::COMPUTE, crate::queues::WHY_FETCH);
        crate::cardzones::behind(crate::queues::COMPUTE, crate::cardzones::WAIT_FETCH);
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` on host queue `queue`
    /// (`crate::queues`), behind the flights whose fence values `after`
    /// names per host queue (the title's value waits before them met by
    /// those flights' bottom-of-pipe writes), and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, queue: usize, after: [u64; 2]) {
        drop(self.execute_late_group(lists, order, queue, after, None, None));
    }

    /// Split title submissions keep the submission lock across the groups
    /// so other queues cannot insert work between their sends.
    pub(super) fn execute_late_group<'a>(
        &'a self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        queue: usize,
        after: [u64; 2],
        submitted: Option<SubmissionGuard<'a>>,
        prepared: Option<Prepared>,
    ) -> Option<SubmissionGuard<'a>> {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return submitted;
        }
        // Whether the submission lock is this call's own (an unsplit
        // submission), not its caller's across a split's groups.
        let own_lock = submitted.is_none();
        // The profiler's zones of what is done here around the submission.
        let _zones = crate::submitzones::enter(crate::submitzones::Place::Join);
        late_threads();
        let sent = {
            let runs: smallvec::SmallVec<[&HostList; 32]> = order.iter().map(|&i| lists[i].host()).collect();
            // Every detached list occurs at least once in `order`. Any
            // extra entry reuses the same native recording.
            self.submit(&runs, true, false, queue, after, order.len() == lists.len(), submitted, prepared)
        };
        let Some((submitted, sent, native)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return None;
        };
        let most = publish_flight(sent, lists, order);
        crate::submitzones::to(crate::submitzones::Place::Most);
        if most {
            LATE_FULL.store(true, Ordering::Relaxed);
            // The flight and its writes are published. With
            // `LARP_HOST_OFFLOCK_PREP` an unsplit submission waits for room
            // without the submission lock, so the other queue's submissions
            // are not held behind it (each checks for room itself before
            // taking the lock, [`late_admission`]). A split submission's
            // caller keeps its lock across the groups.
            if own_lock && crate::perf_flags::host_offlock_prep() {
                drop(submitted);
                recycle_submit_lists(native);
                relay_wait(WHY_MOST, |line| line.lists < late_most());
                LATE_FULL.store(false, Ordering::Relaxed);
                return None;
            }
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < late_most());
            LATE_FULL.store(false, Ordering::Relaxed);
        }
        // A split caller must keep its guard across groups. For the usual
        // unsplit call let other submitters in before the COM releases.
        let guard = (!own_lock).then_some(submitted);
        recycle_submit_lists(native);
        guard
    }

    /// Runs `list`, a closed list of frame generation's
    /// (`crate::dlssfg`), on the graphics queue, behind everything sent to
    /// it so far, and signals `fence` with `value` behind it. The list
    /// reads the texture the title presents and textures of the caller's
    /// own, and writes those and the swap chain's buffer: nothing a flight
    /// lands, so it is no flight and nothing settles for it.
    pub(crate) fn run_own(&self, list: &ID3D12GraphicsCommandList, fence: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
        // SAFETY: a closed list, our queue and the caller's fence.
        unsafe {
            crate::residency::execute(&self.queues[crate::queues::GRAPHICS], &[Some(list.cast()?)]);
            self.queues[crate::queues::GRAPHICS].Signal(fence, value)?;
        }
        self.card_mark(crate::queues::GRAPHICS, ClockMark::Private(fence.clone(), value));
        Ok(())
    }

    /// The adapter selected for this device, never the title's emulated adapter.
    pub(crate) fn nr_adapter(&self) -> Option<DXGI_ADAPTER_DESC1> {
        // SAFETY: a live DXGI adapter, queried once when NR is requested.
        unsafe { self.adapter.as_ref()?.GetDesc1() }.ok()
    }

    /// [`Host::run_own`] for a list of the layer's that reads the picture
    /// the title presents and what the title's lists made for it (on
    /// either host queue), and writes only private textures (`crate::dlss::nr`).
    /// Neither is a flight's, so the cross-queue tracking does not see
    /// them: the graphics queue goes behind every compute flight in the
    /// air first, and the list is marked as a send of the layer's, so that
    /// every compute queue submission from here on goes behind it
    /// ([`Host::graphics_send`], [`Host::sends_signal`]). Under the
    /// submission lock, as the layer's other sends are.
    pub(crate) fn run_own_over_picture(
        &self,
        list: &ID3D12GraphicsCommandList,
        fence: &ID3D12Fence,
        value: u64,
    ) -> windows::core::Result<()> {
        let locking = crate::submitzones::within(crate::submitzones::Kind::Lock);
        let _submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        drop(locking);
        self.graphics_send(crate::queues::SEND_LAYER_PASSES, |_| false);
        self.run_own(list, fence, value)
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    pub(super) fn execute_own(&self, list: &HostList) -> u64 {
        late_threads();
        let Some((submitted, sent, native)) = self.submit(&[list], true, true, crate::queues::GRAPHICS, [0; 2], false, None, None) else {
            return 0;
        };
        let number = sent.number;
        publish_flight(sent, Vec::new(), Vec::new());
        drop(submitted);
        recycle_submit_lists(native);
        number
    }

    /// Waits until the thread that lands flights ([`relay_worker`]) has
    /// landed everything in the air ([`late`]) and nothing is being landed.
    /// Every point that settled the flights comes here, so each still sees
    /// title memory, fences and bottom-of-pipe values as after a settle.
    /// `submitted` is the submission lock's value (held by the caller; the
    /// landing thread never takes it); `why` one of the `WHY_` places.
    /// Nothing happens if nothing flies.
    pub(super) fn settle(&self, _submitted: &mut [u64; 2], why: usize) {
        if !late() {
            return;
        }
        let _zone = larp_tracy::zone!("settle: every flight landed", "why {why}");
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
        relay_wait(why, Line::idle);
    }
}
