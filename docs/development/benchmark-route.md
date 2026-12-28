# The benchmark flight

The runtime can fly the game's camera along a fixed path, so that two builds
can be compared over the same places without a player. It is for developers:
`scripts/bench/bench.py` turns it on for its own runs, and nothing in the launcher
does.

```powershell
python scripts/bench/bench.py --work F:\bench --game F:\game --route flight --settle 175 --runs 3 --build ref=F:\old --build new=F:\new
```

A lap has three legs. Before each one the camera waits 20 s at its start while
the place streams in; then it flies for 60 s.

| Leg | Speed | Place |
|---|---|---|
| `open` | 108 km/h | a road through open country |
| `city` | 100 km/h | city streets, a few metres above the ground |
| `fast` | 220 km/h | a road into and through built-up country |

The first lap fills the caches and does not count: it goes the same way three
times as fast, with waits of 5 s, and takes 75 s. `--laps` says how many count
after it (1 by default), 4 minutes each. So a run takes 315 s besides the
loading and `--settle`.

A leg during which the world left the screen does not count and is flown again
in the next lap, once.

For each leg the script prints the FPS, the 1% low, the stutters and the peak
VRAM, and compares them between the builds. `run.json` has them under `legs`,
with a picture of each place taken during the wait. The peak VRAM is the whole
card's, other programs included, read once a second.

A run gives no result when a leg never showed the world throughout, the game
was paused in it, another window was in front, draws were dropped, or the VRAM
was not read throughout. A hang does count: when the flight stands
still for more than 3 s, a frame at least a third as long has to be in the
frame times, or it is taken for a pause.

The path depends on the time alone, so a slower build sees the same places in
the same time, in fewer frames. The clock stands at noon and the weather is
held at the title's `sunny`, which has clouds.
Traffic and people are the game's own and differ from run to run: compare
several runs, and trust a difference only above the noise the script prints.
Both builds need the flight; one from before it cannot be the reference.

## Switches inside one run

Whole flights of one build differ by 4 to 6%, so a change of 1% would need
dozens of them. Two counted laps with `LARP_AB` tell it in one run, for up to
eight switches that can change while the game runs:

```
python scripts/bench/bench.py ... --runs 1 --laps 2 --env LARP_AB=LARP_CUT_LEND+LARP_SPLIT_FIT,2
python scripts/bench/bench_ab.py F:\bench\runs\<run>\log.txt
```

On the flight a stretch of two seconds is a place of the lap, and each switch
goes the other way at that place in the next lap. The reader compares every
place with itself and prints what each switch does to the frame time, for the
lap and for each leg, with its error. Patterns of on and off that no switch
uses are read as well: what they show is the noise of that run. It does not
suit switches whose effect outlasts a stretch, such as caches and memory.

## What keeps it away from a player's save

`LARP_BENCH_ROUTE=flight` alone does nothing but log a warning. The runtime
also wants a file `bench-copy` in the data folder that holds that folder's own
path, and no link anywhere inside the folder. The script writes the file into
the copy it makes for each run; a player's folder has none. The flight starts
when the script puts `bench-go` there. It is for game build 1.0.2.1 only: on
another one, or with other code at its addresses, it is not hooked.

Only the camera moves. The player stays where the save has them.

## The save

The flight starts from `golden-flight/` in the work folder, or from
`golden-boat/` if there is none. The boat save stands at the start of a mission.
Nobody plays it, so the title ends it, shows a black screen at the frame cap for
5 to 20 s and loads the save again, 411 to 416 s after the player gets control
in six runs. With `--settle 175` that was 341 to 354 s after the start of the
flight. One counted lap ends before that. More laps do not, and every second
more of `--settle` brings it closer. Builds whose first lap still takes 4
minutes have the black screen in the city of lap 2 and fly that leg again: such
a run takes about 11 minutes. For more laps put a save in free roam into
`golden-flight/`, and its steps into `scripts/bench/routes/flight.txt`.

## Known limits

The title streams the world around the camera, and the pictures of the first
runs show vehicles there: a normal flow on the open road, only a few in the
city. Traffic and people may still gather around the player. The city leg would
then ask less of the processor than driving there does.
