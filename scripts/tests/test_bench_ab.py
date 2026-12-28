"""Run: python -m unittest discover -s scripts/tests"""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import bench_ab

LEGS = ("open", "city", "fast")


def line(switches, lap, number, end_ms, frames, flipped):
    ways = "".join("01"[bench_ab.on_in(i, number) != flipped] for i in range(len(switches)))
    said = " ".join(f"{us}:{draws}:{prep}" for us, draws, prep in frames)
    return f"2026-12-26T00:00:00.0Z  INFO larp_gpu::abtest: ab|{'+'.join(switches)}|{ways}|{end_ms}|{lap}:{number}|{said} "


def stretch(rng, us, draws=6000, prep=8000):
    """Two seconds of frames of about `us`."""
    frames, passed = [], 0
    while passed < 2_000_000:
        frame = max(1000, round(us * rng.gauss(1, 0.04)))
        frames.append((frame, draws, prep))
        passed += frame
    return frames, passed / 1000


def flight(effects, seed=1, laps=(1, 2, 3), black=(), hitch=()):
    """A log: every place has its own speed, every lap too, and each switch
    makes a frame longer by its percentage while it is on."""
    rng = random.Random(seed)
    place = [rng.uniform(35_000, 65_000) for _ in range(120)]
    switches, now, lines = list(effects), 1_000_000.0, []
    for lap in laps:
        for number in range(120):
            leg, into = divmod(number, 40)
            if into in (0, 10):
                lines.append(f"INFO bench route: lap {lap} {LEGS[leg]} {'hold' if into == 0 else 'start'} unix_ms={round(now)}")
            us = place[number] * (1 + 0.03 * lap) * rng.gauss(1, 0.01)
            for i, effect in enumerate(effects.values()):
                if bench_ab.on_in(i, number) != (lap % 2 == 1):
                    us *= 1 + effect / 100
            frames, lasted = stretch(rng, us, draws=3 if (lap, number) in black else 6000)
            if (lap, number) in hitch:
                frames.append((900_000, 6000, 8000))
                lasted += 900
            now += lasted
            lines.append(line(switches, lap, number, round(now), frames, lap % 2 == 1))
    return "\n".join(lines)


def effects_of(log):
    switches, stretches, legs = bench_ab.read(log)
    table, left_out = bench_ab.rows("run", stretches, legs)
    return dict(zip(switches, bench_ab.fit(table, lambda r: r.y))), table, left_out


class ReadsSwitches(unittest.TestCase):
    def test_each_switch_of_a_flight_gets_its_own_effect(self):
        found, table, left_out = effects_of(flight({"LARP_A": -3.0, "LARP_B": 2.0, "LARP_C": 0.0}))
        for name, true in (("LARP_A", -3.05), ("LARP_B", 1.98), ("LARP_C", 0.0)):
            effect, error = found[name]
            self.assertAlmostEqual(effect, true, delta=0.6, msg=name)
            self.assertLess(error, 0.3)
        # The first lap does not count, nor the stretch in which the camera jumps to a leg.
        self.assertEqual((len(table), left_out), (117, 3))
        self.assertEqual({row.leg for row in table}, set(LEGS))

    def test_a_place_without_the_world_or_with_a_hitch_does_not_count(self):
        hidden = {(3, n) for n in range(12, 20)}
        found, table, left_out = effects_of(flight({"LARP_A": -3.0}, black=hidden, hitch={(2, 60), (3, 95)}))
        self.assertEqual((len(table), left_out), (109, 11))
        self.assertAlmostEqual(found["LARP_A"][0], -3.05, delta=0.6)

    def test_a_flight_of_one_counted_lap_has_nothing_to_compare(self):
        self.assertEqual(effects_of_rows(flight({"LARP_A": 1.0}, laps=(1, 2))), [])

    def test_standing_runs_are_compared_within_blocks(self):
        rng, now, lines = random.Random(5), 0.0, []
        for number in range(170):
            on = bench_ab.on_in(0, number)
            us = 50_000 * (1 + number / 1000) * (0.96 if on else 1.0) * rng.gauss(1, 0.01)
            frames, lasted = stretch(rng, us)
            now += lasted
            lines.append(line(["LARP_A"], 0, number, round(now), frames, False))
        found, table, left_out = effects_of("\n".join(lines))
        self.assertEqual((len(table), left_out), (160, 10))
        self.assertAlmostEqual(found["LARP_A"][0], -4.08, delta=0.6)

    def test_the_report_marks_what_is_beyond_the_noise(self):
        switches, stretches, legs = bench_ab.read(flight({"LARP_A": -5.0, "LARP_NOTHING": 0.0}))
        lines = bench_ab.report(switches, bench_ab.rows("run", stretches, legs)[0])
        self.assertEqual(lines[0].split(), ["all", *LEGS, "preparing"])
        self.assertRegex(lines[1], r"^LARP_A +-[45]\.\d\d \+-0\.\d\d\*")
        self.assertRegex(lines[2], r"^LARP_NOTHING +[+-]0\.\d\d \+-0\.\d\d ")
        self.assertTrue(lines[3].startswith("what no switch reads"))

    def test_the_patterns_are_those_of_the_runtime(self):
        source = Path(__file__).resolve().parents[2] / "crates/larp-gpu/src/diagnostics/abtest.rs"
        text = source.read_text(encoding="utf-8")
        self.assertIn("(stretch & (2 * switch as u32 + 1)).count_ones() % 2 == 1", text)
        self.assertIn("const MOST: usize = 8;", text)


def effects_of_rows(log):
    _, stretches, legs = bench_ab.read(log)
    return bench_ab.rows("run", stretches, legs)[0]


if __name__ == "__main__":
    unittest.main()
