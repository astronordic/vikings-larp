"""Reads what LARP_AB measured (crates/larp-gpu/src/diagnostics/abtest.rs) from the logs of runs.

    python scripts/bench/bench_ab.py runs/<run>/log.txt [more logs of the same switches]

For each switch: how much longer (+) or shorter (-) a frame takes with it on, in
percent, and the standard error. On the benchmark's flight each place of an even
lap is compared with the same place of the odd lap after it, where every switch
goes the other way. Without a flight each block of 16 stretches is compared
within itself.

There are eight patterns of on and off. Those that no switch uses are fitted
too: what they read is what this run reads for nothing at all.
"""

import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import NamedTuple

PATTERNS = 8
# The frames begun before the switches turned, and the camera's jump to a leg.
SETTLE_MS = 400
JUMP_MS = 2000
# A black screen draws two or three things a frame, the world thousands.
WORLD_DRAWS = 1500
BLOCK = 16

LINE = re.compile(r"\bab\|([^|]*)\|([01]*)\|(\d+)\|(\d+):(\d+)\|(.*)")
LEG = re.compile(r"bench route: lap \d+ (\w+) (hold|start) unix_ms=(\d+)")


class Stretch(NamedTuple):
    lap: int
    number: int
    start: float
    end: float
    frame_us: float
    prep_us: float
    draws: float


class Row(NamedTuple):
    """One comparison: `y` in percent, and for each pattern how much of its
    switch's effect is in it."""

    group: object
    leg: str
    y: float
    prep: float
    x: tuple


def on_in(pattern, number):
    """Which way a pattern goes in a stretch; abtest.rs has the same line."""
    return (number & (2 * pattern + 1)).bit_count() % 2 == 1


def read(log):
    """The switches, the stretches with enough frames, and the legs' starts."""
    switches, stretches, legs = None, [], []
    for line in log.splitlines():
        if leg := LEG.search(line):
            legs.append((int(leg[3]), leg[1], leg[2]))
        if not (found := LINE.search(line)):
            continue
        names = found[1].split("+")
        if switches not in (None, names):
            raise ValueError("the log has two sets of switches")
        switches = names
        frames = [tuple(map(int, frame.split(":"))) for frame in found[6].split()]
        end, passed, kept = int(found[3]), 0, []
        for frame in frames:
            passed += frame[0]
            if passed > SETTLE_MS * 1000:
                kept.append(frame)
        if len(kept) >= 4:
            us, draws, prep = zip(*kept)
            start = end - passed / 1000
            stretches.append(Stretch(int(found[4]), int(found[5]), start, end, fmean(us), fmean(prep), median(draws)))
    return switches or [], stretches, legs


def leg_of(stretch, legs):
    """The leg a stretch lies in, or None right after the camera's jump."""
    name = "standing"
    for at, leg, what in legs:
        if at <= (stretch.start + stretch.end) / 2:
            name = leg
        if what == "hold" and stretch.start < at + JUMP_MS and at < stretch.end:
            return None
    return name


def percent(new, old):
    return 100 * math.log(new / old) if new > 0 and old > 0 else 0.0


def rows(run, stretches, legs):
    """The comparisons of one run, and how many places it had to leave out."""
    flown = {(s.lap, s.number): s for s in stretches if s.lap > 1}
    found, left_out = [], 0
    for (lap, number), one in sorted(flown.items()):
        if lap % 2 or not (other := flown.get((lap + 1, number))):
            continue
        leg = leg_of(one, legs)
        if leg is None or leg_of(other, legs) is None or min(one.draws, other.draws) < WORLD_DRAWS:
            left_out += 1
            continue
        # (in an odd lap a switch is on where its pattern is not)
        x = tuple(-1.0 if on_in(i, number) else 1.0 for i in range(PATTERNS))
        found.append(Row((run, lap), leg, percent(other.frame_us, one.frame_us), percent(other.prep_us, one.prep_us), x))
    if found:
        return found, left_out
    blocks = defaultdict(list)
    for s in stretches:
        if s.lap == 0 and s.draws >= WORLD_DRAWS:
            blocks[s.number // BLOCK].append(s)
    for block, own in blocks.items():
        if len(own) < BLOCK:
            left_out += len(own)
            continue
        for s in own:
            x = tuple(float(on_in(i, s.number)) for i in range(PATTERNS))
            found.append(Row((run, block), "standing", percent(s.frame_us, 1.0), percent(s.prep_us, 1.0), x))
    return found, left_out


def solve(matrix):
    """The inverse of a small matrix, or None if it has none."""
    size = len(matrix)
    work = [[*row, *(float(i == j) for j in range(size))] for i, row in enumerate(matrix)]
    for i in range(size):
        pivot = max(range(i, size), key=lambda k: abs(work[k][i]))
        if abs(work[pivot][i]) < 1e-9:
            return None
        work[i], work[pivot] = work[pivot], work[i]
        work[i] = [value / work[i][i] for value in work[i]]
        for k in range(size):
            if k != i:
                factor = work[k][i]
                work[k] = [a - factor * b for a, b in zip(work[k], work[i])]
    return [row[size:] for row in work]


def fit(table, value):
    """Least squares with a constant for each group: (effect, standard error)
    of each pattern, or None with too little to tell. Places a hitch fell into
    are left out once, by how far they lie from the first fit."""
    for again in (True, False):
        groups = defaultdict(list)
        for row in table:
            groups[row.group].append(row)
        means = {g: (fmean(value(r) for r in own), [fmean(r.x[i] for r in own) for i in range(PATTERNS)]) for g, own in groups.items()}
        ys = [value(r) - means[r.group][0] for r in table]
        xs = [[a - b for a, b in zip(r.x, means[r.group][1])] for r in table]
        freedom = len(table) - len(groups) - PATTERNS
        inverse = solve([[sum(x[i] * x[j] for x in xs) for j in range(PATTERNS)] for i in range(PATTERNS)]) if freedom > 3 else None
        if inverse is None:
            return None
        sums = [sum(x[i] * y for x, y in zip(xs, ys)) for i in range(PATTERNS)]
        effects = [sum(a * b for a, b in zip(row, sums)) for row in inverse]
        rest = [y - sum(a * b for a, b in zip(effects, x)) for x, y in zip(xs, ys)]
        limit = 4 * 1.4826 * median(map(abs, rest))
        kept = [row for row, error in zip(table, rest) if abs(error) <= limit]
        if not again or len(kept) == len(table):
            spread = sum(e * e for e in rest) / freedom
            return [(effect, math.sqrt(spread * inverse[i][i])) for i, effect in enumerate(effects)]
        table = kept


def report(switches, table):
    """The lines to print."""
    legs = list(dict.fromkeys(row.leg for row in table))
    columns = [("all", table, lambda r: r.y)]
    if len(legs) > 1:
        columns += [(leg, [row for row in table if row.leg == leg], lambda r: r.y) for leg in legs]
    columns.append(("preparing", table, lambda r: r.prep))
    fits = [(name, fit(own, value)) for name, own, value in columns]
    width = max(map(len, [*switches, "what no switch reads"]))
    lines = [" ".join([" " * width, *(f"{name:>14}" for name, _ in fits)])]
    for i, switch in enumerate(switches):
        cells = []
        for _, found in fits:
            if not found:
                cells.append(f"{'-':>14}")
                continue
            effect, error = found[i]
            noise = nothing(found, len(switches))
            sure = "*" if abs(effect) > 2.5 * max(error, noise or 0.0) else " "
            cells.append(f"{effect:+6.2f} +-{error:.2f}{sure}")
        lines.append(" ".join([f"{switch:<{width}}", *(f"{cell:>14}" for cell in cells)]))
    if len(switches) < PATTERNS:
        noises = [nothing(found, len(switches)) if found else None for _, found in fits]
        cells = (f"{'-' if n is None else f'{n:.2f} ':>14}" for n in noises)
        lines.append(" ".join([f"{'what no switch reads':<{width}}", *cells]))
    return lines


def nothing(found, used):
    """What the patterns without a switch read, as a root mean square."""
    unused = [effect for effect, _ in found[used:]]
    return math.sqrt(fmean(e * e for e in unused)) if unused else None


def main(paths):
    switches, table, left_out = None, [], 0
    for path in paths:
        names, stretches, legs = read(Path(path).read_text(encoding="utf-8", errors="replace"))
        if not names:
            sys.exit(f"{path}: no line of LARP_AB")
        if switches not in (None, names):
            sys.exit(f"{path}: other switches than the first log")
        switches = names
        own, missing = rows(path, stretches, legs)
        table += own
        left_out += missing
    if not table:
        sys.exit("nothing to compare: a flight needs two counted laps, a standing run 16 stretches")
    print(f"{len(table)} comparisons, {left_out} left out. Frame time with the switch on, in percent: minus is faster, * is beyond 2.5 errors.")
    print("\n".join(report(switches, table)))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
