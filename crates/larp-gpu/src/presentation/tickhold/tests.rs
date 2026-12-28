use super::*;

/// A title and a card: a tick, then the render thread's and the submit
/// thread's part, one frame at a time in each, the frame's work sent in
/// `PIECES` as it is ready, and the card running one after the other.
struct Title {
    hold: Hold,
    /// When the update, the render and the submit thread and the card
    /// are free.
    free: [i64; 4],
    number: u64,
    /// Landings the relay has not told yet.
    air: Vec<(u64, i64, i64)>,
    shown: Vec<i64>,
    begun: Vec<i64>,
}

const PIECES: i64 = 10;

impl Title {
    fn new(margin: i64) -> Self {
        Self { hold: Hold::new(margin), free: [1; 4], number: 0, air: Vec::new(), shown: Vec::new(), begun: Vec::new() }
    }

    /// Everything the relay saw up to `now`.
    fn tell(&mut self, now: i64) {
        let (told, air) = std::mem::take(&mut self.air).into_iter().partition(|a: &(u64, i64, i64)| a.2 <= now);
        self.air = air;
        for (number, sent, done) in told {
            self.hold.landed(number, sent, done);
        }
    }

    /// One frame of these lengths. `keep`: with the hold.
    fn frame(&mut self, tick: i64, render: i64, card: i64, keep: bool) {
        let frame = self.begun.len() as u64 + 1;
        let ready = self.free[0];
        self.tell(ready);
        let began = if keep { self.hold.plan(frame, ready).unwrap_or(ready) } else { ready };
        assert!(began - ready <= self.hold.most());
        self.hold.began(frame, began, began - ready);
        self.begun.push(began);
        // The tick ends once the render thread took the frame before.
        let built = (began + tick).max(self.free[1]);
        self.free[0] = built;
        self.hold.built(frame, began + tick);
        self.hold.taken(frame, built);
        for piece in 1..=PIECES {
            self.number += 1;
            let sent = (built + render * piece / PIECES).max(self.free[2]);
            let done = sent.max(self.free[3]) + card / PIECES;
            self.free[3] = done;
            self.air.push((self.number, sent, done));
        }
        self.hold.presented(frame, self.number);
        // The submit thread is in a present until the card is done with
        // the frame before; the render thread ends a frame once the
        // present before it was made.
        let ahead = self.shown.last().copied().unwrap_or(0);
        let call = (built + render).max(self.free[2]);
        self.free[1] = call;
        self.free[2] = call.max(ahead);
        self.hold.returned(frame, self.free[2] - call);
        self.shown.push(self.free[3]);
    }

    fn period(&self, last: usize) -> i64 {
        let s = &self.shown[self.shown.len() - last - 1..];
        (s[last] - s[0]) / last as i64
    }

    /// How far nineteen of twenty pictures are at most off the time the
    /// title's world moved on by, from one to the next.
    fn uneven(&self, last: usize) -> i64 {
        let n = self.shown.len();
        let mut off: Vec<i64> = (n - last..n)
            .map(|i| ((self.shown[i] - self.shown[i - 1]) - (self.begun[i] - self.begun[i - 1])).abs())
            .collect();
        off.sort_unstable();
        off[last * 19 / 20]
    }

    /// From the ticks' beginnings to their frames' ends.
    fn age(&self, last: usize) -> i64 {
        let n = self.shown.len();
        (n - last..n).map(|i| self.shown[i] - self.begun[i]).sum::<i64>() / last as i64
    }
}

fn jitter(i: usize, of: i64) -> i64 {
    (i as i64 * 7919 + 13) % (2 * of + 1) - of
}

#[test]
fn a_busy_card_keeps_its_pace_and_frames_get_younger() {
    let run = |keep: bool| {
        let mut t = Title::new(3_000);
        for i in 0..600 {
            t.frame(11_000 + jitter(i, 800), 9_000 + jitter(i * 3, 800), 26_000, keep);
        }
        (t.period(300), t.age(300))
    };
    let (free, held) = (run(false), run(true));
    assert!((free.0 - 26_000).abs() < 50, "{free:?}");
    assert!((held.0 - 26_000).abs() < 50, "{held:?}");
    assert!(held.1 + 12_000 < free.1, "{held:?} {free:?}");
}

/// The title's threads take longer or shorter from frame to frame, now and
/// then a lot: the ticks keep their beat, the card its work.
#[test]
fn held_ticks_keep_a_beat() {
    let run = |keep: bool, steady: Option<[i64; 2]>| {
        let mut t = Title::new(2_000);
        t.hold.steady = steady;
        for i in 0..900 {
            let long = if i % 31 == 0 { 5_000 } else { 0 };
            t.frame(9_000 + jitter(i, 1_500) + long, 8_000 + jitter(i * 3, 1_500), 23_000 + jitter(i * 7, 600), keep);
        }
        (t.period(400), t.age(400), t.uneven(400))
    };
    let (free, loose, steady) = (run(false, None), run(true, None), run(true, Some(STEP)));
    assert!((steady.0 - free.0).abs() < 100, "{free:?} {steady:?}");
    assert!(steady.1 + 8_000 < free.1, "{free:?} {steady:?}");
    assert!(steady.2 < loose.2 && steady.2 <= 2_000, "{loose:?} {steady:?}");
}

/// The render thread is the limit: its frames get younger as well, and no
/// fewer.
#[test]
fn ticks_that_would_wait_for_the_render_thread_begin_later() {
    let run = |keep: bool, ready: Option<i64>| {
        let mut t = Title::new(2_000);
        t.hold.ready = ready;
        for i in 0..600 {
            t.frame(13_000 + jitter(i, 700), 22_500 + jitter(i * 3, 700), 19_000, keep);
        }
        (t.period(300), t.age(300), t.uneven(300))
    };
    let (free, card, both) = (run(false, None), run(true, None), run(true, Some(READY_US)));
    // The card alone shows no use for a hold there.
    assert_eq!(free, card);
    assert!((both.0 - free.0).abs() < 60, "{free:?} {both:?}");
    assert!(both.1 + 4_000 < free.1 && both.2 <= free.2, "{free:?} {both:?}");
    // Where the ticks themselves are, nothing is held.
    let mut t = Title::new(2_000);
    for i in 0..600 {
        t.frame(24_000 + jitter(i, 700), 9_000, 19_000, true);
    }
    assert!((t.period(300) - 24_000).abs() < 60, "{}", t.period(300));
}

#[test]
fn a_line_that_is_there_is_let_out_without_losing_the_card() {
    let mut t = Title::new(3_000);
    for i in 0..200 {
        t.frame(11_000 + jitter(i, 800), 9_000, 26_000, false);
    }
    let (old, from) = (t.age(50), t.shown.len());
    for i in 0..200 {
        t.frame(11_000 + jitter(i, 800), 9_000, 26_000, true);
    }
    // Not one frame later for it.
    let worst = t.shown[from - 1..].windows(2).map(|w| w[1] - w[0]).max().unwrap();
    assert!(worst < 26_050, "{worst}");
    assert!(t.age(50) + 25_000 < old, "{} {old}", t.age(50));
}

/// A line of `card` frames, then the hold for `held` more: how long before
/// the card is free each of their ticks began, and how often it would
/// have given up.
fn let_out(t: &mut Title, card: i64, held: usize) -> (Vec<i64>, u32) {
    for i in 0..200 {
        t.frame(12_800 + jitter(i, 800), 17_000, card, false);
    }
    let mut stuck = 0;
    let leads = (0..held).map(|i| {
        t.frame(12_800 + jitter(i, 800), 17_000, card, true);
        stuck += u32::from(t.hold.stuck());
        t.hold.lead.unwrap()
    });
    (leads.collect(), stuck)
}

#[test]
fn a_line_that_was_let_out_does_not_come_back() {
    for card in [26_000, 34_000, 41_500] {
        let mut t = Title::new(3_000);
        let from = 200;
        let (leads, stuck) = let_out(&mut t, card, 400);
        // Later and later, but for what the ticks differ by.
        let back = leads.windows(2).map(|l| l[1] - l[0]).max().unwrap();
        assert!(back < 3_000, "{card}: {back} {leads:?}");
        assert_eq!(stuck, 0, "{card}");
        let worst = t.shown[from - 1..].windows(2).map(|w| w[1] - w[0]).max().unwrap();
        assert!(worst < card + 50, "{card}: {worst}");
        assert!(t.age(100) < card + 25_000, "{card}: {}", t.age(100));
    }
}

#[test]
fn a_tick_nothing_is_known_for_is_never_held_past_the_card() {
    // Presents stood in all of the last frames and do no more. The card
    // is done with the frame ahead at 100 ms, the title ready at 60.
    let plan = |lead: i64, keep: bool| {
        let last = Way { frame: 40, done: 100_000, ..Way::default() };
        let mut hold = Hold { last: Some(last), lead: Some(lead), keep, ..Hold::new(2_000) };
        hold.needs.extend([None; WINDOW]);
        hold.works.extend([42_000; PERIODS]);
        hold.presents.extend([(38, 9_000), (39, 100), (40, 100)]);
        hold.plan(41, 60_000)
    };
    assert_eq!(plan(25_000, true), Some(75_000));
    // The last tick took long and the next one is to catch up.
    assert_eq!((plan(0, true), plan(-15_000, true)), (None, None));
    assert_eq!(plan(25_000, false), None);
}

#[test]
fn a_line_of_slow_frames_is_let_out_as_well() {
    for card in [56_000, 60_000, 80_000] {
        let mut t = Title::new(3_000);
        let (leads, stuck) = let_out(&mut t, card, 200);
        let out = leads.iter().position(|&l| l < 40_000);
        assert!(out.is_some_and(|n| n < 60), "{card}: {out:?}");
        assert_eq!(stuck, 0, "{card}");
        assert!((t.period(100) - card).abs() < 50, "{card}: {}", t.period(100));
        assert!(t.age(100) < card + 25_000, "{card}: {}", t.age(100));
    }
}

#[test]
fn the_longest_hold_goes_by_the_frames() {
    let of = |period: i64, by_frame: bool| {
        let mut hold = Hold { by_frame, ..Hold::new(0) };
        hold.periods.extend([period; PERIODS]);
        hold.most()
    };
    assert_eq!(Hold::new(0).most(), Hold::MOST);
    assert_eq!((of(26_000, true), of(60_000, true), of(240_000, true)), (Hold::MOST, 60_000, Hold::EVER));
    assert_eq!(of(60_000, false), Hold::MOST);
}

#[test]
fn a_line_built_behind_slow_threads_is_let_out_again() {
    let mut t = Title::new(3_000);
    for round in 0..6 {
        // The title's threads are the limit, then the card is.
        for i in 0..100 {
            t.frame(33_000 + jitter(i, 1_000), 12_000, 20_000, true);
        }
        for i in 0..200 {
            t.frame(11_000 + jitter(i, 800), 9_000, 26_000, true);
        }
        assert!(t.age(50) < 55_000, "{round}: {}", t.age(50));
        assert!((t.period(100) - 26_000).abs() < 60, "{round}: {}", t.period(100));
    }
}

#[test]
fn presents_that_stand_whatever_it_does_make_it_give_up() {
    let mut h = Hold::new(2_000);
    let mut ticks = 0;
    for frame in 1.. {
        h.returned(frame, 8_000);
        ticks += 1;
        if h.stuck() {
            break;
        }
    }
    assert_eq!(ticks, STUCK);
    // A line that is let out in time never does, nor a present now and then.
    for frame in 0..20_000 {
        h.returned(frame, if frame % 400 < 130 || frame % 7 == 0 { 8_000 } else { 100 });
        assert!(!h.stuck(), "{frame}");
    }
    assert_eq!((rest_ms(0), rest_ms(1), rest_ms(200)), (30_000, 60_000, 7_680_000));
}

#[test]
fn the_need_leaves_out_a_long_frame_but_not_what_the_scene_does() {
    let of = |needs: &[i64]| {
        let mut hold = Hold::new(0);
        hold.needs.extend(needs.iter().map(|&n| Some(n)));
        hold.need()
    };
    assert_eq!(of(&[]), None);
    assert_eq!(of(&[9_000]), Some(9_000));
    assert_eq!(of(&[9_000, 9_100, 40_000, 35_000, 9_300]), Some(9_300));
    assert_eq!(of(&[9_000, 9_100, 12_000, 9_300]), Some(12_000));
    // Three of them are how it is now.
    assert_eq!(of(&[9_000, 40_000, 41_000, 39_000]), Some(41_000));
}

#[test]
fn one_long_frame_leaves_the_hold_to_those_behind_it() {
    // The tick's part and the render thread's, in turn.
    for (tick, render) in [(30_000, 0), (0, 30_000)] {
        let mut t = Title::new(3_000);
        for i in 0..300 {
            t.frame(11_000 + jitter(i, 800), 9_000 + jitter(i * 3, 800), 26_000, true);
        }
        let calm = t.age(100);
        t.frame(11_000 + tick, 9_000 + render, 26_000, true);
        for i in 0..8 {
            t.frame(11_000 + jitter(i, 800), 9_000 + jitter(i * 3, 800), 26_000, true);
        }
        for i in 0..WINDOW {
            t.frame(11_000 + jitter(i, 800), 9_000 + jitter(i * 3, 800), 26_000, true);
        }
        let after = t.age(WINDOW);
        assert!(after < calm + 2_000, "{after} after {calm}");
    }
}

#[test]
fn slow_threads_are_not_held() {
    let run = |keep: bool| {
        let mut t = Title::new(3_000);
        for i in 0..600 {
            t.frame(33_000 + jitter(i, 1_000), 12_000, 20_000, keep);
        }
        t.period(300)
    };
    assert!((run(true) - run(false)).abs() < 100, "{} {}", run(true), run(false));
}

#[test]
fn a_scene_that_gets_heavier_takes_the_hold_back_at_once() {
    let mut t = Title::new(3_000);
    for i in 0..300 {
        t.frame(8_000 + jitter(i, 500), 6_000, 26_000, true);
    }
    let before = t.shown.len();
    for i in 0..200 {
        t.frame(17_000 + jitter(i, 500), 9_000, 27_000, true);
    }
    // What the card stood without work for in all, in milliseconds.
    let lost: i64 = t.shown[before - 1..].windows(2).map(|w| w[1] - w[0] - 27_000).sum();
    assert!(lost < 30_000, "{lost}");
    assert!((t.period(100) - 27_000).abs() < 50, "{}", t.period(100));
}

#[test]
fn a_scene_that_gets_lighter_keeps_the_card_busy() {
    let mut t = Title::new(3_000);
    for i in 0..300 {
        t.frame(11_000 + jitter(i, 800), 9_000 + jitter(i * 3, 800), 35_000, true);
    }
    let before = t.shown.len();
    for i in 0..100 {
        t.frame(11_000 + jitter(i, 800), 9_000 + jitter(i * 3, 800), 22_000, true);
    }
    let lost: i64 = t.shown[before - 1..].windows(2).map(|w| w[1] - w[0] - 22_000).sum();
    assert!(lost < 30_000, "{lost}");
    assert!((t.period(50) - 22_000).abs() < 50, "{}", t.period(50));
}

#[test]
fn a_long_frame_or_a_stop_never_holds_for_long() {
    let mut t = Title::new(3_000);
    for i in 0..300 {
        let long = if i % 50 == 49 { 90_000 } else { 26_000 };
        t.frame(9_000, 7_000, long, true);
    }
    // The title stood in a menu for a minute: `frame` checks every hold.
    for f in &mut t.free {
        *f += 60_000_000;
    }
    for _ in 0..100 {
        t.frame(9_000, 7_000, 26_000, true);
    }
    assert!((t.period(50) - 26_000).abs() < 50, "{}", t.period(50));
}

#[test]
fn presents_told_after_their_landing_count_too() {
    let mut h = Hold::new(3_000);
    for f in 1..=40u64 {
        let t = f as i64 * 20_000;
        h.began(f, t, 0);
        h.landed(2 * f, t + 10_000, t + 15_000);
        h.landed(2 * f + 1, t + 11_000, t + 28_000);
        h.presented(f, 2 * f + 1);
    }
    assert_eq!(h.last.map(|w| w.frame), Some(40));
    assert_eq!(h.period(), Some(20_000));
    assert_eq!(h.needs.len(), WINDOW);
    // Nothing but the last frame is known of a much later one.
    assert_eq!(h.plan(41 + AHEAD, 0), None);
}

#[test]
fn a_synced_screen_with_room_leaves_the_ticks_to_the_hold() {
    let run = |hold: &mut Hold, period: i64, pictures: i64, frames: u32| {
        hold.periods = [period; PERIODS].into();
        (0..frames).map(|_| hold.roomy(6_667, pictures)).last().unwrap()
    };
    let mut hold = Hold::new(0);
    // 42 frames a second on a screen of 150 Hz, then with one more
    // generated to each.
    assert!(!run(&mut hold, 23_800, 1, ROOM_FRAMES[0] - 1) && run(&mut hold, 23_800, 1, 1));
    assert!(run(&mut hold, 23_800, 2, 200));
    // Three more to each take all of the refreshes: the driver's.
    assert!(run(&mut hold, 27_000, 4, ROOM_FRAMES[1] - 1) && !run(&mut hold, 27_000, 4, 1));
    // Between the two bounds it stays as it is.
    let between = 6_667 * 100 / 85;
    assert!(!run(&mut hold, between, 1, 200));
    assert!(run(&mut hold, 23_800, 1, 200) && run(&mut hold, between, 1, 200));
    // One long or short frame says nothing, nor does a title that stood
    // still, whose next frames are not known yet.
    assert!(run(&mut hold, 7_000, 1, 1) && run(&mut hold, 23_800, 1, 1) && run(&mut hold, 7_000, 1, ROOM_FRAMES[1] - 1));
    hold.forget();
    assert!(hold.roomy(6_667, 1));
}

#[test]
fn the_ticks_are_the_drivers_until_the_hold_would_hold_them() {
    let run = |hold: &mut Hold, held: i64, ticks: u32| (0..ticks).map(|_| hold.useful(held)).last().unwrap();
    let mut hold = Hold::new(0);
    // The title's threads are the limit: nothing to hold.
    assert!(!run(&mut hold, 0, 10 * LOOKS) && !run(&mut hold, TAKES.1 - 1, LOOKS));
    // The card is, and it has to be for a while.
    assert!(!run(&mut hold, 8_000, LOOKS - 1) && run(&mut hold, 8_000, 1));
    // A short hold in some of them keeps them; none gives them back.
    for _ in 0..3 {
        assert!(run(&mut hold, KEEPS.1, KEEPS.0) && run(&mut hold, 0, LOOKS - KEEPS.0));
    }
    // A cut or a load changes nothing by itself.
    hold.forget();
    assert!(hold.useful && !run(&mut hold, 0, LOOKS));
    // Every now and then is not enough to take them.
    assert!(!run(&mut hold, 8_000, TAKES.0 - 1) && !run(&mut hold, 0, LOOKS + 1 - TAKES.0));
}

#[test]
fn a_hold_that_had_nothing_to_hold_waits_longer_each_time() {
    let run = |hold: &mut Hold, held: i64, looks: u32| (0..looks * LOOKS).map(|_| hold.useful(held)).last().unwrap();
    // The title's threads are the limit, and only the driver's sleep makes
    // the hold look useful: it takes the ticks and gives them back.
    let mut hold = Hold::new(0);
    let mut pause = PAUSES[0];
    for _ in 0..10 {
        assert!(run(&mut hold, 7_000, 1) && !run(&mut hold, 0, 1));
        assert!(!run(&mut hold, 7_000, pause), "{pause}");
        pause = (pause * 2).min(PAUSES[1]);
    }
    assert_eq!(pause, PAUSES[1]);
    // Useful for long, it is asked again soon after the next time.
    assert!(run(&mut hold, 7_000, 1 + SETTLED) && !run(&mut hold, 0, 1));
    assert!(!run(&mut hold, 7_000, PAUSES[0]) && run(&mut hold, 7_000, 1));
    // Another number of generated frames is another matter.
    assert!(!run(&mut hold, 0, 1));
    hold.generated(1);
    assert!(run(&mut hold, 7_000, 1));
    assert!(!run(&mut hold, 0, 1));
    hold.generated(1);
    assert!(!run(&mut hold, 7_000, PAUSES[0]));
}

#[test]
fn what_a_tick_would_have_been_held_changes_nothing() {
    let mut title = Title::new(2_000);
    for _ in 0..80 {
        title.frame(6_000, 6_000, 20_000, true);
    }
    let frame = title.begun.len() as u64 + 1;
    let now = title.free[0];
    let (lead, ways) = (title.hold.lead, title.hold.ways.len());
    let would = title.hold.would(frame, now);
    title.hold.steady = None;
    assert_eq!(would, title.hold.plan(frame, now).map_or(0, |at| at - now));
    assert!(would > 0, "{would}");
    title.hold.would(frame, now);
    assert!(title.hold.counted.is_none() && title.hold.lead == lead && title.hold.ways.len() == ways);
}

#[test]
fn a_tick_without_a_present_is_left_out() {
    let mut h = Hold::new(3_000);
    h.began(1, 1, 0);
    h.began(2, 20_000, 0);
    h.presented(2, 5);
    h.landed(5, 30_000, 40_000);
    assert_eq!(h.last.map(|w| w.frame), Some(2));
    assert!(h.ways.is_empty());
}

/// A look's ticks, all held `held`, with the card without work for `dry`
/// before each frame: whether the driver has the ticks after it.
fn look(lend: &mut Lend, held: i64, dry: i64) -> bool {
    let mut has = false;
    for _ in 0..LOOKS {
        lend.done(dry);
        has = lend.tick(held);
    }
    has
}

#[test]
fn a_line_nothing_can_be_held_for_is_lent_to_the_driver_until_the_hold_holds() {
    let mut lend = Lend::default();
    assert!(!look(&mut lend, 3_000, 200));
    assert!(look(&mut lend, 0, 200));
    // The driver's sleep has taken the line away.
    assert!(!look(&mut lend, 4_000, 200));
    for _ in 0..50 {
        assert!(!look(&mut lend, 4_000, 200));
    }
    // After that long the next pause is the shortest again.
    assert_eq!((lend.rest, lend.rests), (0, PAUSES[0]));
}

#[test]
fn nothing_is_lent_where_the_card_stands_without_work() {
    let mut lend = Lend::default();
    assert!((0..500).all(|_| !look(&mut lend, 0, 3_300)));
    // Nor before enough frames were done to know.
    let mut lend = Lend::default();
    assert!((0..LOOKS * 9).all(|_| !lend.tick(0)));
}

#[test]
fn ticks_the_driver_does_not_help_are_lent_ever_more_seldom() {
    let mut lend = Lend::default();
    let had: Vec<bool> = (0..2_000).map(|_| look(&mut lend, 0, 0)).collect();
    assert_eq!(had[..12], [true, true, true, false, false, false, false, false, true, true, true, false]);
    assert!(had[1_000..].iter().filter(|&&h| h).count() <= 16);
    // More or fewer generated frames are another matter.
    let mut hold = Hold::new(1_000);
    hold.lend = lend;
    hold.forget();
    assert_eq!(hold.lend.rests, PAUSES[1]);
    hold.generated(3);
    assert_eq!(hold.lend.rests, PAUSES[0]);
}
