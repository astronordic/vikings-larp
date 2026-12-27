"""Scores benchmark runs from LARP_FRAME_TIMES logs and compares two builds.

Each log line is `<unix ms> <us> <us> ...`: the frame times of one report
interval, stamped when the interval ended.
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import fmean, median

NEIGHBOURS = 30
STUTTER_FACTOR = 2.0
MIN_RUNS = 2
# Metric -> whether a higher value is better.
# `vram_peak_mb` is there only for the legs of a flight (bench_flight.py).
METRICS = {"fps": True, "low1": True, "low01": True, "longest_ms": False, "stutters": False, "vram_peak_mb": False}


def frame_ends(text):
    """(end in unix us, frame time in us) of every frame, in order."""
    lines = text.split("\n")
    # Without a final newline the last line may be half written.
    for line in lines[:-1]:
        fields = line.split()
        if len(fields) < 2:
            continue
        stamp, *times = map(int, fields)
        end = stamp * 1000 - sum(times)
        for us in times:
            end += us
            yield end, us


def parse_frame_times(text, start_ms, end_ms):
    """Frame times (us) of the frames that ended inside [start_ms, end_ms]."""
    return [us for end, us in frame_ends(text) if start_ms * 1000 <= end <= end_ms * 1000]


def _low(slowest_first, share):
    count = max(1, round(len(slowest_first) * share))
    return 1e6 / fmean(slowest_first[:count])


def _stutters(times):
    count = 0
    for i, us in enumerate(times):
        around = times[max(0, i - NEIGHBOURS):i] + times[i + 1:i + 1 + NEIGHBOURS]
        if around and us > STUTTER_FACTOR * median(around):
            count += 1
    return count


def score(times_us):
    if not times_us:
        raise ValueError("no frames in the measured window")
    slowest = sorted(times_us, reverse=True)
    return {
        "frames": len(times_us),
        "fps": len(times_us) * 1e6 / sum(times_us),
        "low1": _low(slowest, 0.01),
        "low01": _low(slowest, 0.001),
        "longest_ms": slowest[0] / 1000,
        "stutters": _stutters(times_us),
    }


def compare(a, b):
    """Compares runs of build `b` with runs of build `a`.

    The noise is the wider of the two builds' own run-to-run ranges. A
    difference of the means inside it proves nothing.
    """
    report = {}
    for name, higher_is_better in METRICS.items():
        if not all(name in run for run in (*a, *b)):
            continue
        old, new = [r[name] for r in a], [r[name] for r in b]
        delta = fmean(new) - fmean(old)
        noise = max(max(old) - min(old), max(new) - min(new))
        base = fmean(old) or 1.0
        proven = min(len(old), len(new)) >= MIN_RUNS and abs(delta) > noise
        verdict = "noise"
        if proven:
            verdict = "gain" if (delta > 0) == higher_is_better else "loss"
        report[name] = {
            "a": fmean(old),
            "b": fmean(new),
            "delta_pct": 100 * delta / base,
            "noise_pct": 100 * noise / base,
            "verdict": verdict,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", nargs="+", type=Path, required=True, help="run.json files of the reference")
    parser.add_argument("--b", nargs="+", type=Path, required=True, help="run.json files of the candidate")
    args = parser.parse_args()
    a, b = ([json.loads(p.read_text(encoding="utf-8"))["score"] for p in paths] for paths in (args.a, args.b))
    print(f"{'metric':<12}{'a':>10}{'b':>10}{'delta':>9}{'noise':>9}  verdict")
    for name, r in compare(a, b).items():
        print(f"{name:<12}{r['a']:>10.2f}{r['b']:>10.2f}{r['delta_pct']:>8.1f}%{r['noise_pct']:>8.1f}%  {r['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
