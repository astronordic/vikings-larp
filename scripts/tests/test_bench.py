import sys
import tempfile
import types
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))


@unittest.skipUnless(sys.platform == "win32", "the harness is Windows only")
class OptionTest(unittest.TestCase):
    def setUp(self):
        import bench

        self.bench = bench

    def test_a_build_gets_the_shared_options_and_its_own_over_them(self):
        options = [self.bench.option(t) for t in ("b:LARP_X=2", "LARP_X=1", "LARP_Y=C:\\a=b", "a:LARP_Z=3")]
        self.assertEqual(self.bench.chosen(options, "a"), {"LARP_X": "1", "LARP_Y": "C:\\a=b", "LARP_Z": "3"})
        self.assertEqual(self.bench.chosen(options, "b"), {"LARP_X": "2", "LARP_Y": "C:\\a=b"})

    def test_a_profile_can_be_for_one_build(self):
        options = [self.bench.profile_option(t) for t in ("base", "b:fg")]
        self.assertEqual(self.bench.chosen(options, "a"), {"": "base"})
        self.assertEqual(self.bench.chosen(options, "b"), {"": "fg"})

    def test_a_route_starts_from_its_own_save_when_there_is_one(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / "golden").mkdir()
            self.assertEqual(self.bench.golden_for(work, "boat"), work / "golden")
            (work / "golden-boat").mkdir()
            self.assertEqual(self.bench.golden_for(work, "boat"), work / "golden-boat")

    def test_lost_draws_are_summed_from_the_five_second_lines(self):
        line = ("2026-12-25T18:51:{:09.6f}Z  INFO larp_gpu::host: {} fps, 39.3 ms/frame (6.4 ms preparing: copies 0.7 ms "
                "0.9 MB; 1.1 ms on the GPU; 0.1 ms copying back 0.0 MB), 4347 draws/frame; dropped per frame: {} without "
                "a host pipeline (21 being made), {} indirect executions\n")
        other = "2026-12-25T18:51:26.761307Z  INFO larp_gpu::pipeline::make: pipeline: stall on draw/dispatch ms=59\n"
        text = (line.format(18, "30.0", 0, 0) + other + line.format(23, "20.0", 80, 20)
                + line.format(29, "25.0", 0, 2) + line.format(34, "30.0", 0, 0))
        # 100 a frame at 20 FPS for 5 s, then 2 at 25 FPS for 6 s.
        self.assertEqual(self.bench.lost_draws(text), (10300, 11))
        self.assertEqual(self.bench.lost_draws(line.format(18, "30.0", 1, 0)), (150, 5))
        self.assertEqual(self.bench.lost_draws(other), (0, 0))

    def test_every_route_file_reads(self):
        for path in self.bench.ROUTES.glob("*.txt"):
            menu, world, route = self.bench.read_route(path.stem)
            self.assertTrue(menu, path.name)

    def test_the_flight_takes_the_save_and_the_steps_of_the_boat_route(self):
        menu, world, route = self.bench.read_route("flight")
        self.assertEqual((menu, world), self.bench.read_route("boat")[:2])
        self.assertEqual(self.bench.flight_of(route), "flight")
        self.assertIsNone(self.bench.flight_of(self.bench.read_route("boat")[2]))
        self.assertIsNone(self.bench.flight_of([]))
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            self.assertEqual(self.bench.golden_for(work, "flight"), work / "golden")
            (work / "golden-boat").mkdir()
            self.assertEqual(self.bench.golden_for(work, "flight"), work / "golden-boat")
            (work / "golden-flight").mkdir()
            self.assertEqual(self.bench.golden_for(work, "flight"), work / "golden-flight")

    def test_the_marker_names_the_folder_of_this_run(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            (data / self.bench.FLIGHT_GO).touch()
            self.bench.allow_flight(data)
            self.assertEqual((data / "bench-copy").read_text(encoding="utf-8"), str(data.resolve()))
            self.assertFalse((data / "bench-go").exists())


class FrontTest(unittest.TestCase):
    def forward(self, unattended, front):
        import bench
        game = types.SimpleNamespace(process=types.SimpleNamespace(pid=1), in_front=lambda: front)
        with (
            mock.patch.object(bench, "window_of", return_value=7),
            mock.patch.object(bench, "seconds_unattended", return_value=unattended),
            mock.patch.object(bench, "put_in_front") as put,
        ):
            bench.Game.come_forward(game)
        return put.call_count

    def test_the_game_takes_the_front_only_from_a_pc_nobody_uses(self):
        self.assertEqual(self.forward(600, front=False), 1)
        self.assertEqual(self.forward(600, front=True), 0)
        self.assertEqual(self.forward(5, front=False), 0)


class FakeFlight:
    """A game of two legs whose clock is the harness' own: `sleep` moves both."""

    def __init__(self, folder, ready="ready, 2 legs", draws=4000, front=True, left_out_in=None, black=()):
        self.data, self.log_path, self.frames = folder, folder / "log.txt", folder / "frames.txt"
        self.now, self.draws, self.front, self.captured_in = 0.0, draws, front, []
        self.stage = self.start = None
        self.left_out_in = left_out_in
        # Seconds after the flight's start without the world on the screen.
        self.black = black
        self.gpu = types.SimpleNamespace(rows=[], between=lambda start, end: {"window": (start, end)})
        self.frames.write_text("", encoding="ascii")
        self.log_path.write_text(f"bench route: {ready}\n", encoding="utf-8")

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        for _ in range(round(seconds * 10)):
            self.now += 0.1
            self.tick()

    def tick(self):
        at = round(self.now * 1000)
        if at % 5000 == 0:
            into = -1 if self.start is None else (at - self.start) / 1000
            self.say(at, 2 if any(a < into <= b for a, b in self.black) else self.draws)
        if at % 1000 == 0:
            self.gpu.rows.append((at, 5000.0, 90.0, 2500.0, 60.0, 8.0))
            self.write(self.frames, f"{at} " + " ".join(["20000"] * 50))
        if self.start is None:
            if not (self.data / "bench-go").exists():
                return
            self.start = at
        leg, into = divmod((at - self.start) / 1000, 80)
        stage = (int(leg) // 2 + 1, ("open", "city")[int(leg) % 2], "start" if into >= 20 else "hold")
        if stage != self.stage:
            if self.stage and self.stage[2] == "start":
                self.write(self.log_path, f"bench route: lap {self.stage[0]} {self.stage[1]} end unix_ms={at} paused=0")
            self.write(self.log_path, f"bench route: lap {stage[0]} {stage[1]} {stage[2]} unix_ms={at}")
            self.stage = stage

    def say(self, at, draws):
        lost = 2 if self.stage and self.stage[0] == self.left_out_in else 0
        clock = datetime.fromtimestamp(at / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")
        self.write(self.log_path, f"{clock}Z  INFO larp_gpu::host: 50.0 fps, 20.0 ms/frame, {draws} draws/frame; "
                   f"dropped per frame: {lost} without a host pipeline (1 being made), 0 indirect executions")

    @staticmethod
    def write(path, line):
        with open(path, "a", encoding="utf-8", newline="\n") as out:
            out.write(line + "\n")

    def check(self):
        pass

    def in_front(self):
        return self.front

    def capture(self):
        self.captured_in.append(self.stage)
        return Path(f"{self.stage[1]}.png")


@unittest.skipUnless(sys.platform == "win32", "the harness is Windows only")
class FlyTest(unittest.TestCase):
    def fly(self, laps=1, **game):
        import bench

        with tempfile.TemporaryDirectory() as folder:
            self.game = FakeFlight(Path(folder), **game)
            with mock.patch.object(bench, "time", self.game):
                return bench.fly(self.game, laps)

    def test_a_flight_gives_each_leg_its_figures(self):
        result, problems = self.fly()
        self.assertEqual(problems, set())
        self.assertEqual(list(result["legs"]), ["open", "city"])
        for name, leg in result["legs"].items():
            self.assertAlmostEqual(leg["fps"], 50.0)
            self.assertEqual((leg["vram_peak_mb"], leg["draws"], leg["capture"]), (5000.0, 4000, f"{name}.png"))
        start, end = result["gpu"]["window"]
        self.assertEqual(end - start, 140_000)

    def test_pictures_are_taken_only_while_the_camera_waits(self):
        self.fly(laps=2)
        self.assertEqual(self.game.captured_in, [(2, "open", "hold"), (2, "city", "hold")])

    def test_what_spoils_a_flight_is_said(self):
        self.assertEqual(self.fly(front=False)[1], {"another window was in front"})
        with self.assertRaisesRegex(ValueError, "before a leg that counts"):
            self.fly(draws=12)

    def test_a_leg_that_went_black_is_flown_again(self):
        # Lap 2 is flown from 160 s to 320 s, its city leg from 260 s.
        result, problems = self.fly(black=[(265, 275)])
        self.assertEqual(problems, set())
        self.assertEqual(result["legs"]["city"]["draws"], 4000)
        self.assertEqual(self.game.stage, (4, "open", "hold"))
        # Not for ever: here the city of lap 3 goes black as well.
        problems = self.fly(black=[(265, 275), (425, 435)])[1]
        self.assertEqual(problems, {"the world was not shown throughout city in enough laps"})
        # A black screen in the warm-up or between two legs costs nothing.
        self.assertEqual(self.fly(black=[(20, 60), (322, 330)])[1], set())
        self.assertEqual(self.game.stage, (3, "open", "hold"))

    def test_draws_left_out_count_after_the_first_lap(self):
        for lap, lost in ((1, False), (2, True)):
            result, problems = self.fly(left_out_in=lap)
            self.assertEqual((problems, result["lost_draws"] > 0), (set(), lost))

    def test_a_build_without_the_flight_or_one_that_refused_fails(self):
        import bench

        for ready, why in (("nothing", "has no fixed flight"), ("not flown: a link", "not flown: a link")):
            with self.assertRaisesRegex(bench.RunFailed, why):
                self.fly(ready=ready)
            self.assertIsNone(self.game.start)


if __name__ == "__main__":
    unittest.main()
