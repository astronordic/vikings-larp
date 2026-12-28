import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import bench_flight as bf


def line(text):
    return f"2026-12-25T17:41:20.795020Z  INFO larp_hle::benchroute: bench route: {text}\n"


def drew(start, end, draws=6000):
    """The runtime's lines from `start` to `end` (ms), one a second."""
    return "".join(
        f"{datetime.fromtimestamp(t / 1000, timezone.utc):%Y-%m-%dT%H:%M:%S.%f}Z  INFO larp_gpu::host: 50.0 fps, "
        f"20.0 ms/frame, {draws} draws/frame; dropped per frame: 0\n"
        for t in range(start, end + 1, 1000)
    )


def lap(n, start, names=("open", "city"), paused=0):
    """Legs of 10 s with a wait of 5 s before each, from `start` (ms)."""
    text = ""
    for name in names:
        text += line(f"lap {n} {name} hold unix_ms={start}")
        text += line(f"lap {n} {name} start unix_ms={start + 5000}")
        text += line(f"lap {n} {name} end unix_ms={start + 15000} paused={paused}")
        start += 15000
    return text


def frames(start, end, ms):
    """A frame log with one line a second."""
    return "".join(f"{t} " + " ".join([str(ms * 1000)] * (1000 // ms)) + "\n" for t in range(start + 1000, end + 1, 1000))


def samples(start, end, mb, step=1000):
    return [(t, mb, 90.0, 2500.0, 60.0) for t in range(start, end + 1, step)]


class FlightTest(unittest.TestCase):
    def setUp(self):
        # Lap 1 at 0 s and lap 2 at 30 s; the city is slower and fuller.
        self.drew = line("ready, 3 legs") + drew(0, 91_000)
        self.log = self.drew + lap(1, 0) + lap(2, 30_000)
        self.frames = frames(0, 45_000, 20) + frames(45_000, 61_000, 40)
        self.samples = samples(0, 45_000, 6000.0) + samples(45_500, 61_000, 7000.0)

    def score(self, laps=1):
        return bf.score(bf.read(self.log), laps, self.frames, self.samples)

    def test_each_leg_is_scored_by_itself_and_the_first_lap_does_not_count(self):
        self.frames = frames(0, 30_000, 100) + frames(30_000, 45_000, 20) + frames(45_000, 61_000, 40)
        legs, total, problems = self.score()
        self.assertEqual(problems, [])
        self.assertEqual(list(legs), ["open", "city"])
        self.assertAlmostEqual(legs["open"]["fps"], 50.0)
        self.assertAlmostEqual(legs["city"]["fps"], 25.0)
        self.assertEqual((legs["open"]["vram_peak_mb"], legs["city"]["vram_peak_mb"]), (6000.0, 7000.0))
        # The whole flight: 500 frames and 250 in 20 s, near enough.
        self.assertAlmostEqual(total["fps"], 37.5, delta=0.2)
        self.assertEqual(total["vram_peak_mb"], 7000.0)

    def test_two_laps_are_scored_together(self):
        self.log += lap(3, 60_000)
        self.frames += frames(61_000, 91_000, 10)
        self.samples += samples(61_000, 91_000, 7500.0)
        legs, _, problems = self.score(laps=2)
        self.assertEqual(problems, [])
        self.assertAlmostEqual(legs["open"]["fps"], 75.0, delta=0.5)
        self.assertEqual(legs["open"]["vram_peak_mb"], 7500.0)

    def test_a_missing_leg_is_a_problem(self):
        self.log = self.drew + lap(1, 0) + lap(2, 30_000, names=("open",))
        self.assertEqual(self.score()[2], ["the world was not shown throughout city in enough laps"])

    def test_a_leg_without_the_world_is_left_out_for_a_later_one(self):
        def flown(*black):
            shown = "".join(drew(a, b, draws) for a, b, draws in black)
            return bf.counted_legs(bf.read(shown + lap(1, 0) + lap(2, 30_000) + lap(3, 60_000)), 1)

        legs, missing = flown((0, 51_000, 6000), (52_000, 55_000, 2), (56_000, 91_000, 6000))
        self.assertEqual(([(leg.lap, leg.name) for leg in legs], missing), ([(2, "open"), (3, "city")], []))
        # Two thirds of one of the runtime's lines black, and one that ends after the leg.
        legs, missing = flown((0, 51_000, 6000), (52_000, 52_000, 2000), (53_000, 90_000, 6000), (91_000, 91_000, 2))
        self.assertEqual(([(leg.lap, leg.name) for leg in legs], missing), ([(2, "open"), (3, "city")], []))
        # Black all through, or nothing said about it.
        self.assertEqual(flown((0, 91_000, 2)), ([], ["open", "city"]))
        self.assertEqual(flown(), ([], ["open", "city"]))

    def test_a_flight_that_never_got_to_a_counted_lap_has_no_score(self):
        self.log = line("ready, 3 legs") + lap(1, 0)
        with self.assertRaises(ValueError):
            self.score()

    def test_a_pause_in_a_counted_leg_is_a_problem(self):
        self.log = self.drew + lap(1, 0, paused=9) + lap(2, 30_000)
        self.assertEqual(self.score()[2], [])
        self.log = self.drew + lap(1, 0) + lap(2, 30_000, paused=9)
        self.assertEqual(self.score()[2], ["the game was paused in open", "the game was paused in city"])

    def test_a_gap_counts_as_a_hang_only_if_a_long_frame_was_shown_in_it(self):
        self.log += line("gap from_ms=50500 to_ms=54500")
        self.assertEqual(self.score()[2], ["the flight stood still for 4.0 s in city, and no frame shown is as long"])
        # A hang holds the presents up too: it belongs in the figures.
        self.frames = frames(0, 45_000, 20) + frames(45_000, 50_000, 40) + "54600 4600000\n" + frames(54_600, 61_600, 40)
        legs, _, problems = self.score()
        self.assertEqual(problems, [])
        self.assertAlmostEqual(legs["city"]["longest_ms"], 4600.0)

    def test_a_hang_elsewhere_does_not_explain_a_gap(self):
        self.log += line("gap from_ms=54000 to_ms=58000")
        self.frames = frames(0, 45_000, 20) + "50500 5500000\n" + frames(50_500, 61_500, 40)
        self.assertEqual(len(self.score()[2]), 1)

    def test_a_gap_outside_the_counted_legs_does_not_matter(self):
        self.log += line("gap from_ms=1000 to_ms=6000") + line("gap from_ms=30000 to_ms=34000")
        self.assertEqual(self.score()[2], [])

    def test_vram_that_was_not_sampled_throughout_gives_no_peak(self):
        self.samples = [r for r in self.samples if not 50_000 < r[0] < 56_000]
        legs, total, problems = self.score()
        self.assertEqual(problems, ["the VRAM was not sampled throughout city"])
        self.assertEqual(legs["open"]["vram_peak_mb"], 6000.0)
        self.assertNotIn("vram_peak_mb", legs["city"])
        self.assertNotIn("vram_peak_mb", total)

    def test_a_refusal_is_read(self):
        self.assertEqual(bf.read(line("not flown: no copy")).refused, "not flown: no copy")
        self.assertEqual(bf.read(line("stopped: no weather")).refused, "stopped: no weather")
        self.assertFalse(bf.read("").ready)
        self.assertTrue(bf.read(self.log).ready)
        self.assertIsNone(bf.read(self.log).refused)

    def test_the_log_may_end_in_the_middle_of_a_line(self):
        cut = self.log[: -len(" paused=0\n") - 2]
        self.assertEqual(len(bf.read(cut).legs), 3)


if __name__ == "__main__":
    unittest.main()
