"""Runs the game on fixed routes and scores each run. Windows only.

    python scripts/bench/bench.py --work F:\\bench --game F:\\game --route window --settle 170 --runs 3 --build ref=F:\\before --build new=F:\\after

The work folder must be outside the repository. It holds:
  profiles/<name>.ini   settings.ini used by the runs
  golden/               data folder every run starts from (optional)
  golden-<route>/       the same for one route, instead of golden/
  cache-<build>/        shader cache of each build
  runs/                 one folder per run
"""

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

import bench_flight
import bench_score

ROOT = Path(__file__).resolve().parents[2]
ROUTES = Path(__file__).resolve().parent / "routes"
GAME_EXE = "game_scarlett_master.exe"
TITLE_ID = "7952987A"
RUNTIME_EXES = ("vikings-larp.exe", "tequila.exe")
# A 3D world draws thousands of calls a frame, menus a few hundred.
WORLD_DRAWS = bench_flight.WORLD_DRAWS
WORLD_SECONDS = 5
TITLE_STATS = re.compile(r"\| larp (\d+) fps ([\d.]+) ms/frame (\d+) draws/frame")
DROPPED = re.compile(r"draws dropped|dispatch: dropped|draw: dropped")
# The runtime's line every five seconds or so, for the frames since the one before.
LOST = re.compile(r"^(\S+)Z .* ([\d.]+) fps, .*dropped per frame: (\d+) without a host pipeline \(\d+ being made\), (\d+) indirect", re.M)
# The in-game flight (crates/larp-hle/src/performance/benchroute.rs) runs only in a data
# folder with this file, which holds the folder's own path, and starts when the
# second one is there.
FLIGHT_MARKER = "bench-copy"
FLIGHT_GO = "bench-go"
# No stage of a lap is longer than a minute.
FLIGHT_STAGE_LIMIT = 120
# Laps flown again for legs that did not show the world.
FLIGHT_MORE_LAPS = 1
# The frame times are written every five seconds.
FRAME_LOG_SECONDS = 6

# Nobody has touched the PC for this long: the game may take the front.
UNATTENDED_SECONDS = 60
UNKNOWN_KEY, KEY_UP = 0xE8, 2

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.GetForegroundWindow.restype = wintypes.HWND
user32.SetForegroundWindow.argtypes = [wintypes.HWND]
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)


class RunFailed(Exception):
    pass


def window_of(pid):
    """The visible top-level window of a process, or None."""
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    user32.EnumWindows(visit, 0)
    return found[0] if found else None


def window_text(hwnd):
    buffer = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(hwnd, buffer, 512)
    return buffer.value


class LastInput(ctypes.Structure):
    _fields_ = [("size", wintypes.UINT), ("tick", wintypes.DWORD)]


def seconds_unattended():
    """Since the last key or mouse movement."""
    last = LastInput(ctypes.sizeof(LastInput))
    user32.GetLastInputInfo(ctypes.byref(last))
    return ((kernel32.GetTickCount() - last.tick) & 0xFFFFFFFF) / 1000


def put_in_front(hwnd):
    """Windows lets the program that made the last input choose the window in
    front, and refuses one started from the background. So this presses a key
    that no keyboard has and no program knows."""
    user32.keybd_event(UNKNOWN_KEY, 0, 0, 0)
    user32.keybd_event(UNKNOWN_KEY, 0, KEY_UP, 0)
    user32.SetForegroundWindow(hwnd)


class GpuSampler(threading.Thread):
    """One nvidia-smi reading a second, written to a CSV file."""

    FIELDS = "memory.used,utilization.gpu,clocks.gr,temperature.gpu,pcie.link.width.current"

    def __init__(self, path):
        super().__init__(daemon=True)
        self.path = path
        self.rows = []
        self.process = subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={self.FIELDS}", "--format=csv,noheader,nounits", "-l", "1"],
            stdout=subprocess.PIPE, text=True, creationflags=subprocess.CREATE_NO_WINDOW,
        )

    def run(self):
        with open(self.path, "w", encoding="utf-8") as out:
            out.write("unix_ms," + self.FIELDS + "\n")
            for line in self.process.stdout:
                now = int(time.time() * 1000)
                out.write(f"{now},{line.strip()}\n")
                out.flush()
                try:
                    self.rows.append((now, *(float(v) for v in line.split(","))))
                except ValueError:
                    pass

    def stop(self):
        self.process.terminate()
        self.join(5)

    def between(self, start_ms, end_ms):
        rows = [r for r in self.rows if start_ms <= r[0] <= end_ms]
        if not rows:
            return {}
        return {
            "vram_peak_mb": max(r[1] for r in rows),
            "vram_end_mb": rows[-1][1],
            "gpu_load_pct": sum(r[2] for r in rows) / len(rows),
            "gpu_clock_mhz": sum(r[3] for r in rows) / len(rows),
            # A card not seated well runs on fewer lanes, and slower.
            "pcie_lanes": min(r[5] for r in rows),
        }


class Game:
    """One launch of the game under a runtime build, driven by the input script."""

    def __init__(self, build, install, work, game_dir, run_dir, profile, console, extra_env=None, golden=None):
        self.run_dir = run_dir
        run_dir.mkdir(parents=True)
        self.capture_dir = run_dir / "captures"
        self.capture_dir.mkdir()
        data = run_dir / "data"
        golden = golden or work / "golden"
        if golden.is_dir():
            shutil.copytree(golden, data)
        (data / TITLE_ID).mkdir(parents=True, exist_ok=True)
        if "LARP_BENCH_ROUTE" in (extra_env or {}):
            allow_flight(data)
        shutil.copyfile(work / "profiles" / f"{profile}.ini", data / TITLE_ID / "settings.ini")
        self.data = data
        self.script = run_dir / "input.txt"
        self.script.write_text("# input\n", encoding="ascii")
        self.frames = run_dir / "frames.txt"
        self.log_path = run_dir / "log.txt"
        exe = next((install / name for name in RUNTIME_EXES if (install / name).is_file()), None)
        if exe is None:
            raise RunFailed(f"no runtime executable in {install}")
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("LARP_")}
        env.update({
            "LARP_LOG": "info",
            "NO_COLOR": "1",
            "LARP_GAME_DIR": str(game_dir),
            "LARP_CACHE_DIR": str(work / f"cache-{build}"),
            "LARP_DATA_DIR": str(data),
            "LARP_SHADER_REPLACE": str(install / "shader-replace"),
            "LARP_DLSS_PATH": str(install / "dlss"),
            "LARP_STREAMLINE_DIR": str(install / "streamline"),
            "LARP_RT": "hardware",
            "LARP_ULTRAWIDE": "0",
            "LARP_SUBRENDER_WORKERS": "auto",
            # As the launcher sets them on a PC with 32 GB of RAM.
            "LARP_LAZY_PIPELINES": "0",
            "LARP_QUAD_PREWARM": "0",
            "LARP_MIP_BIAS": "stable",
            "LARP_WEATHER_FIX": "1",
            "LARP_PERF_OVERLAY": "0",
            "LARP_FRAME_TIMES": str(self.frames),
            "LARP_INPUT_SCRIPT": str(self.script),
            "LARP_CAPTURE": str(self.capture_dir),
        })
        env.update(extra_env or {})
        self.log = open(self.log_path, "wb")
        self.process = subprocess.Popen(
            [str(exe), "run", str(game_dir / GAME_EXE), "--execute", "--console", console, "--", "-skipToIIS"],
            cwd=install, env=env, stdin=subprocess.DEVNULL, stdout=self.log, stderr=subprocess.STDOUT,
        )
        self.gpu = GpuSampler(run_dir / "gpu.csv")
        self.gpu.start()

    def send(self, *lines):
        with open(self.script, "a", encoding="ascii", newline="\n") as out:
            out.write("".join(line + "\n" for line in lines))

    def stats(self):
        """(fps, draws a frame) from the window title, or None."""
        hwnd = window_of(self.process.pid)
        match = TITLE_STATS.search(window_text(hwnd)) if hwnd else None
        return (int(match[1]), int(match[3])) if match else None

    def in_front(self):
        hwnd = window_of(self.process.pid)
        return bool(hwnd) and user32.GetForegroundWindow() == hwnd

    def come_forward(self):
        """Players have the game in front, where Windows gives it more of the
        processor and shows its pictures more directly. Not while somebody
        uses the PC: the run then says that it was behind."""
        hwnd = window_of(self.process.pid)
        if hwnd and not self.in_front() and seconds_unattended() > UNATTENDED_SECONDS:
            put_in_front(hwnd)

    def capture(self):
        """Asks the runtime for a picture of a coming frame and waits for it."""
        before = set(self.capture_dir.glob("*.png"))
        (self.capture_dir / "now").touch()
        for _ in range(100):
            time.sleep(0.1)
            new = set(self.capture_dir.glob("*.png")) - before
            if new:
                time.sleep(0.5)
                return max(new, key=lambda p: p.stat().st_mtime)
        return None

    def check(self):
        code = self.process.poll()
        if code is not None:
            raise RunFailed(f"the game ended with code {code:#x}; see {self.log_path}")

    def log_text(self):
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(20)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(20)
        self.gpu.stop()
        self.log.close()


def allow_flight(data):
    """Marks a run's own data folder as the copy it is."""
    (data / FLIGHT_MARKER).write_text(str(data.resolve()), encoding="utf-8")
    # From a golden folder that was a run's.
    (data / FLIGHT_GO).unlink(missing_ok=True)


class LogTail:
    """The whole lines added to a growing log since the last look."""

    def __init__(self, path):
        self.file = open(path, "rb")
        self.rest = b""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.file.close()

    def lines(self):
        *whole, self.rest = (self.rest + self.file.read()).split(b"\n")
        return [line.decode("utf-8", "replace") for line in whole]


def route_sections(name):
    sections = {"from": [], "menu": [], "world": [], "route": []}
    current = None
    for line in (ROUTES / f"{name}.txt").read_text(encoding="ascii").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        if line.startswith("["):
            current = sections[line.strip("[]")]
        else:
            current.append(line)
    return sections


def read_route(name):
    """A route file: `[menu]` steps from the launch, `[world]` steps once the
    world is drawn (to skip a scene, say), `[route]` steps from the start of
    the measurement. `[from]` names a route whose save, menu and world steps
    it takes. The one step `fly <name>` under `[route]` is the fixed flight
    of the runtime (LARP_BENCH_ROUTE)."""
    sections = route_sections(name)
    if sections["from"]:
        menu, world, _ = read_route(sections["from"][0])
        return menu, world, sections["route"]
    return sections["menu"], sections["world"], sections["route"]


def flight_of(route):
    return route[0].split()[1] if route and route[0].startswith("fly ") else None


def golden_for(work, route):
    own = work / f"golden-{route}"
    if own.is_dir():
        return own
    base = route_sections(route)["from"]
    return golden_for(work, base[0]) if base else work / "golden"


def lost_draws(text):
    """(draws and indirect executions left out, seconds of the log lines that count any)."""
    total = seconds = 0
    before = None
    for at, fps, draws, indirect in LOST.findall(text):
        at = datetime.fromisoformat(at)
        span = (at - before).total_seconds() if before else 5
        before = at
        if lost := int(draws) + int(indirect):
            total += lost * float(fps) * span
            seconds += span
    return round(total), round(seconds)


def wait_for_world(game, limit):
    end = time.monotonic() + limit
    since = None
    while time.monotonic() < end:
        game.check()
        stats = game.stats()
        if stats and stats[1] >= WORLD_DRAWS:
            since = since or time.monotonic()
            if time.monotonic() - since >= WORLD_SECONDS:
                return
        else:
            since = None
        time.sleep(0.5)
    raise RunFailed(f"the world did not load in {limit} s")


def check_flight(flight):
    if flight.refused:
        raise RunFailed(f"the flight was {flight.refused}")
    if not flight.ready:
        raise RunFailed("this build has no fixed flight")


def fly(game, laps):
    """Starts the in-game flight, waits until each leg was flown `laps` times
    with the world on the screen, and gives the part of a run's result that
    comes from it."""
    said, stage, since, started = "", None, time.monotonic(), False
    shots, problems, counted = {}, set(), []
    last_lap = bench_flight.WARM_UP + laps
    with LogTail(game.log_path) as tail:
        while True:
            game.check()
            for line in tail.lines():
                if "bench route:" in line or bench_flight.DREW.match(line):
                    said += line + "\n"
                if "bench route:" in line:
                    continue
                if started and DROPPED.search(line):
                    # Said once a run, so the first lap counts too.
                    problems.add("draws were dropped")
                elif stage and stage[0] > bench_flight.WARM_UP:
                    counted.append(line)
            flight = bench_flight.read(said)
            check_flight(flight)
            if not started:
                (game.data / FLIGHT_GO).touch()
                started = True
            if flight.stage != stage:
                stage, since = flight.stage, time.monotonic()
            waited = time.monotonic() - since
            if waited > FLIGHT_STAGE_LIMIT:
                raise RunFailed(f"the flight did not go on after {stage}")
            # The line that covers the end of a leg comes a few seconds later.
            if stage and stage[0] > last_lap and flight.drew and flight.drew[-1][1] >= flight.legs[-1].end:
                if stage[0] > last_lap + FLIGHT_MORE_LAPS or not bench_flight.counted_legs(flight, laps)[1]:
                    break
            if stage and stage[0] > bench_flight.WARM_UP:
                _, name, what = stage
                if what == "start":
                    if not game.in_front():
                        problems.add("another window was in front")
                elif what == "hold" and waited > 10 and name not in shots:
                    # Of the place, in the wait before the leg: it costs a hitch.
                    shot = game.capture()
                    shots[name] = shot.name if shot else None
            time.sleep(0.5)
    time.sleep(FRAME_LOG_SECONDS)
    legs, total, spoilt = bench_flight.score(flight, laps, game.frames.read_text(encoding="ascii"), game.gpu.rows)
    for name, leg in legs.items():
        leg["capture"] = shots.get(name)
    first = next(leg.start for leg in flight.legs if leg.lap > bench_flight.WARM_UP)
    gpu = game.gpu.between(first, flight.legs[-1].end)
    lost, seconds = lost_draws("\n".join(counted))
    flown = {"score": total, "legs": legs, "gpu": gpu, "lost_draws": lost, "lost_seconds": seconds}
    return flown, problems.union(spoilt)


def run_once(args, build, install, run_dir):
    menu, world, route = read_route(args.route)
    flight = flight_of(route)
    profile = chosen(args.profile, build).get("", "base")
    env = chosen(args.env, build)
    if flight:
        env["LARP_BENCH_ROUTE"] = flight
    game = Game(build, install, args.work, args.game, run_dir, profile, args.console, env, golden_for(args.work, args.route))
    result = {"build": build, "route": args.route, "profile": profile, "env": env, "complete": False}
    try:
        game.send(*menu)
        wait_for_world(game, args.load_limit)
        if flight:
            check_flight(bench_flight.read(game.log_text()))
        game.send(*world)
        game.come_forward()
        time.sleep(args.settle)
        game.come_forward()
        if flight:
            flown, problems = fly(game, args.laps)
            result.update(flown, problems=sorted(problems), complete=not problems)
            return result
        log_before = len(game.log_text())
        game.send(*route)
        start = int(time.time() * 1000)
        problems = set()
        while (now := int(time.time() * 1000)) < start + args.seconds * 1000:
            game.check()
            if not game.in_front():
                problems.add("another window was in front")
            time.sleep(0.5)
        time.sleep(1.5)
        log = game.log_text()[log_before:]
        if DROPPED.search(log):
            problems.add("draws were dropped")
        result["lost_draws"], result["lost_seconds"] = lost_draws(log)
        times = bench_score.parse_frame_times(game.frames.read_text(encoding="ascii"), start, now)
        result["score"] = bench_score.score(times)
        result["gpu"] = game.gpu.between(start, now)
        result["draws"] = (game.stats() or (0, 0))[1]
        shot = game.capture()
        result["capture"] = shot.name if shot else None
        result["problems"] = sorted(problems)
        result["complete"] = not problems
    except (RunFailed, ValueError) as error:
        result["problems"] = [str(error)]
    finally:
        game.stop()
        (run_dir / "run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def pair(text):
    name, _, value = text.partition("=")
    if not name or not value:
        raise argparse.ArgumentTypeError("expected NAME=VALUE")
    return name, value


def option(text):
    """`[BUILD:]NAME=VALUE` as (build or None, name, value)."""
    name, value = pair(text)
    build, colon, rest = name.partition(":")
    return (build, rest, value) if colon else (None, name, value)


def profile_option(text):
    """`[BUILD:]PROFILE` as (build or None, "", profile)."""
    build, colon, rest = text.partition(":")
    return (build, "", rest) if colon else (None, "", text)


def chosen(options, build):
    """The options for one build: those for every build, then its own over them."""
    result = {name: value for owner, name, value in options if owner is None}
    result.update({name: value for owner, name, value in options if owner == build})
    return result


def figures(score):
    vram = f", peak VRAM {score['vram_peak_mb']:.0f} MB" if "vram_peak_mb" in score else ""
    return (f"fps {score.get('fps', 0):.1f}, 1% low {score.get('low1', 0):.1f}, "
            f"stutters {score.get('stutters', '-')}{vram}")


def print_comparison(title, a, b):
    print(f"\n{title}")
    for metric, r in bench_score.compare(a, b).items():
        print(f"  {metric:<13}{r['a']:>9.2f}{r['b']:>9.2f}{r['delta_pct']:>8.1f}%  noise {r['noise_pct']:.1f}%  {r['verdict']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--build", type=pair, action="append", required=True, help="NAME=INSTALL FOLDER; the first is the reference")
    parser.add_argument("--route", required=True)
    parser.add_argument("--profile", type=profile_option, action="append", default=[], help="[BUILD:]PROFILE, base by default")
    parser.add_argument("--console", default="series-s", choices=["series-s", "series-x"])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--laps", type=int, default=1, help="laps of a flight that count, after the first; it takes no --seconds")
    parser.add_argument("--settle", type=int, default=20)
    parser.add_argument("--load-limit", type=int, default=600)
    parser.add_argument("--env", type=option, action="append", default=[], help="[BUILD:]NAME=VALUE, an extra LARP_* variable")
    args = parser.parse_args()
    args.work = args.work.resolve()
    names = {name for name, _ in args.build}
    for owner, _, value in args.env + args.profile:
        if owner is not None and owner not in names:
            parser.error(f"no build named {owner!r} (for {value!r})")
    if args.work == ROOT or ROOT in args.work.parents:
        parser.error("the work folder must be outside the repository")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    results = {name: [] for name, _ in args.build}
    for index in range(args.runs):
        # Alternating the order keeps heat and background work from favouring one build.
        for name, install in args.build if index % 2 == 0 else reversed(args.build):
            run_dir = args.work / "runs" / f"{stamp}-{args.route}-{name}-{index + 1}"
            result = run_once(args, name, Path(install), run_dir)
            lost = f"lost draws {result.get('lost_draws', '-')} in {result.get('lost_seconds', '-')} s"
            print(f"{run_dir.name}: {figures(result.get('score', {}))}, {lost}, {result.get('gpu', {})} {'; '.join(result['problems'])}", flush=True)
            for leg, score in result.get("legs", {}).items():
                print(f"  {leg}: {figures(score)}", flush=True)
            if result["complete"]:
                results[name].append(result)
    reference = args.build[0][0]
    for name, _ in args.build[1:]:
        a, b = results[reference], results[name]
        if a and b:
            print_comparison(f"{reference} -> {name}", [r["score"] for r in a], [r["score"] for r in b])
            for leg in a[0].get("legs", {}):
                print_comparison(f"{reference} -> {name}, {leg}", [r["legs"][leg] for r in a], [r["legs"][leg] for r in b])
    return 0 if all(len(runs) == args.runs for runs in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
