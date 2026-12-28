import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import bench_score as bs


class ScoreTests(unittest.TestCase):
    def test_even_frames(self):
        result = bs.score([10_000] * 100)
        self.assertEqual(result["frames"], 100)
        self.assertAlmostEqual(result["fps"], 100.0)
        self.assertAlmostEqual(result["low1"], 100.0)
        self.assertEqual(result["stutters"], 0)

    def test_low1_is_the_mean_of_the_slowest_percent(self):
        times = [10_000] * 198 + [20_000, 40_000]
        result = bs.score(times)
        self.assertAlmostEqual(result["low1"], 1e6 / 30_000)
        self.assertAlmostEqual(result["low01"], 25.0)
        self.assertAlmostEqual(result["longest_ms"], 40.0)

    def test_one_spike_is_one_stutter(self):
        times = [10_000] * 100 + [50_000] + [10_000] * 100
        self.assertEqual(bs.score(times)["stutters"], 1)

    def test_a_lasting_slowdown_is_not_stutter(self):
        times = [10_000] * 200 + [19_000] * 200
        self.assertEqual(bs.score(times)["stutters"], 0)

    def test_empty_input_is_refused(self):
        with self.assertRaises(ValueError):
            bs.score([])


class ParseTests(unittest.TestCase):
    # A line ends at its stamp: its frames ran in the time just before it.
    def test_keeps_only_frames_inside_the_window(self):
        text = "1000 100000 100000\n2000 200000 200000\n3000 300000 300000\n"
        self.assertEqual(bs.parse_frame_times(text, 1500, 2500), [200_000, 200_000])

    def test_a_line_is_cut_frame_by_frame_at_the_window(self):
        text = "2000 500000 500000\n"
        self.assertEqual(bs.parse_frame_times(text, 1600, 2500), [500_000])

    def test_truncated_last_line_is_ignored(self):
        text = "1000 100000 100000\n1200 1000"
        self.assertEqual(bs.parse_frame_times(text, 0, 5000), [100_000, 100_000])


class CompareTests(unittest.TestCase):
    @staticmethod
    def runs(*fps):
        return [{"fps": f, "low1": f, "low01": f, "longest_ms": 1000 / f, "stutters": 1} for f in fps]

    def test_difference_below_the_spread_is_noise(self):
        got = bs.compare(self.runs(50, 52, 54), self.runs(51, 53, 55))
        self.assertEqual(got["fps"]["verdict"], "noise")

    def test_clear_gain_and_loss(self):
        self.assertEqual(bs.compare(self.runs(50, 50.5, 51), self.runs(60, 60.5, 61))["fps"]["verdict"], "gain")
        self.assertEqual(bs.compare(self.runs(60, 60.5, 61), self.runs(50, 50.5, 51))["fps"]["verdict"], "loss")

    def test_a_shorter_longest_frame_is_a_gain(self):
        got = bs.compare(self.runs(50, 50.5, 51), self.runs(60, 60.5, 61))
        self.assertEqual(got["longest_ms"]["verdict"], "gain")

    def test_single_runs_never_prove_anything(self):
        self.assertEqual(bs.compare(self.runs(50), self.runs(60))["fps"]["verdict"], "noise")


if __name__ == "__main__":
    unittest.main()
