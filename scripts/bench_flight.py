"""Scores the legs of the fixed camera flight (LARP_BENCH_ROUTE) of one run.

The runtime logs where the flight is (`bench route: lap 2 city start
unix_ms=...`), the frame times and the VRAM readings carry the same clock.

Adapted from larpcity 6b06a1bab (Tang and vanya890, GPL-3.0-or-later): a hang
stays in the figures, a pause gives none.
Adapted from larpcity 58f945723 (vanya890, GPL-3.0-or-later): a VRAM peak
counts only if the readings cover the whole window.
"""

import re
from datetime import datetime
from statistics import median
from typing import NamedTuple

import bench_score

# The first lap fills the shader and texture caches.
WARM_UP = 1
# nvidia-smi gives a reading a second.
SAMPLE_GAP_MS = 3000
# A 3D world draws thousands of calls a frame, a black screen two or three.
WORLD_DRAWS = 1500

SAYS = re.compile(r"bench route: (.*)")
LEG = re.compile(r"lap (\d+) (\w+) (hold|start|end) unix_ms=(\d+)(?: paused=(\d+)$)?")
GAP = re.compile(r"gap from_ms=(\d+) to_ms=(\d+)")
# The runtime's line every five seconds or so, for the frames since the one before.
DREW = re.compile(r"^(\S+)Z .* [\d.]+ fps, .* (\d+) draws/frame")


class Leg(NamedTuple):
    lap: int
    name: str
    start: int
    end: int
    paused: int


class Flight(NamedTuple):
    ready: bool
    refused: str | None
    legs: list
    gaps: list
    # The last stage said: (lap, name, "hold" | "start" | "end"), or None.
    stage: tuple | None
    # (from ms, to ms, draws a frame) of each of the runtime's lines.
    drew: list


def read(log):
    """What a run's log says about the flight."""
    ready, refused, stage = False, None, None
    legs, gaps, starts, drew, before = [], [], {}, [], None
    # Without a newline the last line may be half written.
    for line in log.split("\n")[:-1]:
        if draws := DREW.match(line):
            at = round(datetime.fromisoformat(draws[1] + "+00:00").timestamp() * 1000)
            if before is not None:
                drew.append((before, at, int(draws[2])))
            before = at
            continue
        said = SAYS.search(line)
        if not said:
            continue
        text = said[1].strip()
        if text.startswith("ready"):
            ready = True
        elif text.startswith(("not flown", "stopped")):
            refused = text
        elif gap := GAP.match(text):
            gaps.append((int(gap[1]), int(gap[2])))
        elif leg := LEG.match(text):
            lap, name, what, at = int(leg[1]), leg[2], leg[3], int(leg[4])
            stage = (lap, name, what)
            if what == "start":
                starts[lap, name] = at
            elif what == "end" and (lap, name) in starts:
                legs.append(Leg(lap, name, starts[lap, name], at, int(leg[5] or 0)))
    return Flight(ready, refused, legs, gaps, stage, drew)


def drawn(leg, drew):
    """Whether the world was on the screen all through a leg. The title goes
    black for up to 20 s when the mission the save stands in fails, and the
    empty frames, made at the cap, would count as speed. Places differ too:
    the fast road has lines with half the draws of its middle one."""
    inside = [draws for start, end, draws in drew if leg.start <= start and end <= leg.end]
    return bool(inside) and min(inside) >= max(WORLD_DRAWS, 0.4 * median(inside))


def counted_legs(flight, laps):
    """Of each leg the first `laps` flights after the warm-up that show the
    world, and the legs that still lack one."""
    names = dict.fromkeys(leg.name for leg in flight.legs)
    good = {
        name: [leg for leg in flight.legs if leg.name == name and leg.lap > WARM_UP and drawn(leg, flight.drew)][:laps]
        for name in names
    }
    counted = sorted((leg for legs in good.values() for leg in legs), key=lambda leg: leg.start)
    return counted, [name for name, legs in good.items() if len(legs) < laps]


def vram_peak(samples, windows):
    """The highest reading inside the windows; None if the sampler missed a
    part of one, as a peak nobody looked for is no low peak."""
    peaks = []
    for start, end in windows:
        inside = [row for row in samples if start <= row[0] <= end]
        stamps = [start, *(row[0] for row in inside), end]
        if not inside or max(b - a for a, b in zip(stamps, stamps[1:])) > SAMPLE_GAP_MS:
            return None
        peaks.append(max(row[1] for row in inside))
    return max(peaks, default=None)


def explained(gap, ends):
    """Whether a frame shown during the gap was long enough to have caused it.
    In a pause or a menu the game goes on showing short ones."""
    start, end = gap
    longest = max((min(at, end * 1000) - max(at - us, start * 1000) for at, us in ends), default=0)
    return longest * 3 >= (end - start) * 1000


def score(flight, laps, frames, samples):
    """The figures of each leg and of all together over the counted laps, and
    what spoils them. `frames` is the text of the frame time log, `samples`
    the VRAM readings (`(unix ms, MB, ...)`)."""
    counted, missing = counted_legs(flight, laps)
    if not counted:
        raise ValueError("the flight ended before a leg that counts")
    names = list(dict.fromkeys(leg.name for leg in flight.legs))
    problems = [f"the world was not shown throughout {name} in enough laps" for name in missing]
    ends = list(bench_score.frame_ends(frames))
    scores, every_time, every_window = {}, [], []
    for name in names:
        own = [leg for leg in counted if leg.name == name]
        windows = [(leg.start, leg.end) for leg in own]
        times = [us for start, end in windows for us in bench_score.parse_frame_times(frames, start, end)]
        if not times:
            continue
        if any(leg.paused for leg in own):
            problems.append(f"the game was paused in {name}")
        for gap in flight.gaps:
            inside = any(gap[0] < end and start < gap[1] for start, end in windows)
            if inside and not explained(gap, ends):
                seconds = (gap[1] - gap[0]) / 1000
                problems.append(f"the flight stood still for {seconds:.1f} s in {name}, and no frame shown is as long")
        scores[name] = bench_score.score(times)
        scores[name]["draws"] = median(d for start, end, d in flight.drew for a, b in windows if a <= start and end <= b)
        if (peak := vram_peak(samples, windows)) is None:
            problems.append(f"the VRAM was not sampled throughout {name}")
        else:
            scores[name]["vram_peak_mb"] = peak
        every_time += times
        every_window += windows
    total = bench_score.score(every_time)
    if (peak := vram_peak(samples, every_window)) is not None:
        total["vram_peak_mb"] = peak
    return scores, total, problems
