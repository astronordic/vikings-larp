//! Keep every sampled digital KB/M press ([`Taps`]) and pad press
//! ([`PadTaps`]) for the title, however its reads fall: the poll samples
//! every 4 ms, the title reads a pad's current reading once a frame, and a
//! busy scene stalls it for hundreds of ms.
//! A press and release between two reads still reaches one read with the
//! button down; two presses reach three reads as down, up, down. A press
//! waits [`KEEP`] for a read. Never replay taps on a later device, after
//! a long stall, or when another device's hold of the button ends; analog
//! stick motion follows its own rules.
// Ported from larpcity/larp, commit a5be5808 (GPL-3.0-or-later).
use super::PadState;

/// How long an unread press waits for the title: longer than the hitches
/// of a busy scene (a frame of 150-800 ms), not a load's.
const KEEP: u64 = 1_000_000;
/// The most unread presses kept per button (a quick wheel spin, mashing).
const MOST: u8 = 8;

#[derive(Default)]
pub(super) struct Taps {
    /// Held at the last poll.
    previous: u16,
    /// Down in the reading the title read last.
    shown: u16,
    /// Lifted at the last poll, for an unread press.
    lifted: u16,
    /// Presses per button the title has not read yet.
    unread: [u8; 16],
    /// When they go stale: [`KEEP`] after the newest.
    expires: [u64; 16],
}

fn bits(p: PadState) -> u16 {
    (p.buttons & 0x3fff) as u16
        | (u16::from(p.left_trigger > 0.5) << 14)
        | (u16::from(p.right_trigger > 0.5) << 15)
}

impl Taps {
    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }

    pub(super) fn poll(&mut self, mut keys: PadState, active: bool, now: u64) -> PadState {
        if !active {
            self.reset();
            return keys;
        }
        let (press, lift) = self.edges(bits(keys), MOST, now);
        keys.buttons = (keys.buttons | u32::from(press & 0x3fff)) & !u32::from(lift & 0x3fff);
        if press & (1 << 14) != 0 {
            keys.left_trigger = 1.0;
        }
        if press & (1 << 15) != 0 {
            keys.right_trigger = 1.0;
        }
        if lift & (1 << 14) != 0 {
            keys.left_trigger = 0.0;
        }
        if lift & (1 << 15) != 0 {
            keys.right_trigger = 0.0;
        }
        keys
    }

    /// What the title is to see instead of `down`, held at this poll: the
    /// bits shown down for a press it has not read, and those shown up first
    /// because it last saw them down. At most `most` presses wait per bit.
    fn edges(&mut self, down: u16, most: u8, now: u64) -> (u16, u16) {
        let rising = down & !std::mem::replace(&mut self.previous, down);
        let (mut press, mut lift) = (0u16, 0u16);
        for (i, (unread, expires)) in self.unread.iter_mut().zip(&mut self.expires).enumerate() {
            let bit = 1u16 << i;
            if *unread != 0 && now >= *expires {
                *unread = 0;
            }
            if rising & bit != 0 {
                *unread = (*unread + 1).min(most);
                *expires = now.saturating_add(KEEP);
            }
            if *unread != 0 {
                // The title last saw it down: the next press needs an up first.
                if self.shown & bit != 0 {
                    lift |= bit
                } else {
                    press |= bit
                }
            }
        }
        self.lifted = lift;
        (press, lift)
    }

    /// The title read `pad`: a button it now sees down, and did not before,
    /// was a press read. One seen down while the keys lifted it for a press
    /// is held by another device (a physical pad): the press went into that
    /// hold, and kept it would come after the hold ends, as a press of its own.
    pub(super) fn read(&mut self, pad: PadState) {
        let seen = bits(pad);
        let mut held = seen & self.lifted;
        while held != 0 {
            self.unread[held.trailing_zeros() as usize] = 0;
            held &= held - 1;
        }
        let mut read = seen & !self.shown;
        while read != 0 {
            let i = read.trailing_zeros() as usize;
            read &= read - 1;
            self.unread[i] = self.unread[i].saturating_sub(1);
        }
        self.shown = seen;
    }
}

/// [`Taps`] for the pads in the player's hands. The title reads one state a
/// frame and walks no history, so a button pressed and let go inside one long
/// frame was never seen, and two quick presses reached it as one hold: in a
/// busy scene a pad dropped the shots and taps that the keyboard kept.
/// A held button passes as it is. A trigger is only ever shown at a level it
/// had: the furthest of the press, or the least between two.
#[derive(Default)]
pub(super) struct PadTaps {
    taps: Taps,
    /// Held at the last poll. A trigger is from past half way until it is
    /// back under [`LET_GO`]: a finger resting around half way is one press.
    down: u16,
    /// Per trigger: the furthest since it was pressed last.
    peaks: [f32; 2],
    /// Per trigger: the least since it was let go last.
    valleys: [f32; 2],
}

/// A trigger under this was let go.
const LET_GO: f32 = 0.25;
/// The most unread presses kept per pad button: the one the title is about
/// to read and the next. More would still be coming after a mashed button
/// was let go.
const MOST_PAD: u8 = 2;

impl PadTaps {
    pub(super) fn poll(&mut self, mut pad: PadState, active: bool, now: u64) -> PadState {
        if !active {
            *self = Self::default();
            return pad;
        }
        let mut down = (pad.buttons & 0x3fff) as u16;
        for (i, level) in [pad.left_trigger, pad.right_trigger].into_iter().enumerate() {
            let bit = 1u16 << (14 + i);
            let (peak, valley) = (&mut self.peaks[i], &mut self.valleys[i]);
            match (self.down & bit != 0, level) {
                (false, l) if l > 0.5 => (down, *peak) = (down | bit, l),
                (false, l) => *valley = valley.min(l),
                (true, l) if l < LET_GO => *valley = l,
                (true, l) => (down, *peak) = (down | bit, peak.max(l)),
            }
        }
        self.down = down;
        let (press, lift) = self.taps.edges(down, MOST_PAD, now);
        pad.buttons = (pad.buttons | u32::from(press & 0x3fff)) & !u32::from(lift & 0x3fff);
        for (i, level) in [&mut pad.left_trigger, &mut pad.right_trigger].into_iter().enumerate() {
            let bit = 1u16 << (14 + i);
            if press & bit != 0 && *level <= 0.5 {
                *level = self.peaks[i];
            }
            if lift & bit != 0 && *level > 0.5 {
                *level = self.valleys[i];
            }
        }
        pad
    }

    /// The title read `pad` ([`Taps::read`]).
    pub(super) fn read(&mut self, pad: PadState) {
        self.taps.read(pad);
    }
}

#[cfg(test)]
mod tests;
