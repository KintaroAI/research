# Task 00501 · Can a fixed visual memory budget follow rare events across time?

[vm451](../00451-paired-vision-tuning/README.md) recovered the held
cursor command and result pairs that [vm450](../00450-paired-vision/README.md)
lost. [F188](../../llm-fundamentals/00188-search-exception/README.md)
preserved one exceptional attention key and its value beside an
average. Try the selection principle on whole visual codes from the
existing cursor game. The question is whether spending the same
number of slots unevenly lets a reader recover *when* an event occurred
and *what* happened. This is an offline compression test on observed
histories. There is no policy, forecast, model update or learned
attention projection.

## Observations

Use all 288 open maze layouts from vm448, 96 in each original distance
band. Their walls were held out from vm451. Use the path cell at
the recorded internal wall collision. Where there is a collision on
the last path step, use the first such collision instead so some
moves also test cursor and goal overlap. All 288 cases must have a
legal outward step, its reverse and a blocked step into a wall.

Build two histories per maze. Each command uses two frames, the
same speckled lamp over the old board then its true result. Fill
34 commands with missed clicks except for two bursts of two commands
each. One burst moves along the path and immediately reverses. The
other pushes twice into the wall. Neither changes the eventual board.
Swap **whole** bursts, including lamp textures, to form the second
order. Thus each pair has identical start, end and multiset of raw
images. No successful clicks or resets.

Use square_world.lights with seed 50101, first sample per command.
Choose the two positions using NumPy default_rng(50102). Index the
16 four-frame clips after two padding commands from zero. Use
positions 1–6 and 9–14. Even-numbered mazes spend both events on one
side (left when the index modulo four is zero, otherwise right).
Choose uniformly among sorted pairs with gap at least two. Odd mazes
use one event on each side, uniform and independent. The halves of
the history are the two children of a fixed time split. Use the same
positions on both orders. The 144 crowded and 144 spread mazes each
include 48 per original distance band.

With zero-based half-open slices, pack the 68 real frames as either
[4,68) or [1,65). Score precisely the same [8,64) frames in both.
A four-frame event occupies one aligned code or spans two shifted
codes, always within one half. Both packings contain all event frames.
All answers are requested after the complete observation window.
Keep the closed exam sealed.

## Admission

Run the lab's saved vm450 and vm451 regression. Rebuild and check
the actual maze inputs separately. Freeze the vm451 model at
20,000 updates through pairedbase.initial on CPU. Check the checkpoint
hash and unique layout inventory. Use the real encoder and decoder
on all four-frame groups of this new distribution. Read all 36 cells
with the existing tile templates and the command by the brightest
lamp. A tied lamp cannot count as exact. Match every raw frame to
the simulator. Test the measurement by substituting the other order
and separately copying the first idle pair through the history.
Each must yield zero complete clips. Check both against every maze.

Use the vm451 99% floor for direct reconstruction. In **each** packing
require at least 99% for every action, movement, internal collision,
missed click, overlap and command or result phase. The action and
movement checks require both frames in a pair. Check each object's
presence and location as well as all 56 frames together, by order
and crowded versus spread. Require a full pair of orders across
both packings on at least 99% of each layout stratum. The admission
file specifies the minimum counts. Verify the scorer independently
on all direct reads. Stop before testing compression if a required
group fails. A changed codec, generator or readout requires new
admission. Time limit 30 CPU minutes for the comparison including
validation and independent verification. Stop at nonfinite outputs.

## Six read policies

Each completed history has 16 FP32 grids of 64 by 4 by 4. Each
policy emits a bank of grids and one unsigned byte per input grid
giving its bank index. Save and reload these actual bytes. The
reader only receives the bank and indices. Paint one four-frame
clip per stored grid, then place it at every requested time. No
original observations, timestamps of events, commands, labels or
simulator states may guide selection or reading.

| Policy | Slots | How to fill the bank |
|---|---:|---|
| Full | 16 | Each grid unchanged. Also the upstream control. |
| Mean | 2 | One mean per eight-grid half. |
| Time | 6 | Consecutive means of 3, 3 and 2 grids per half. |
| Random | 6 | Two individual grids per half and the mean of the remaining six. |
| Fixed | 6 | Two exceptional grids per half and the mean of the remaining six. |
| Adaptive | 6 | Four exceptional grids anywhere and one remainder mean per half. |

For Fixed and Adaptive use the very same 16 scores. Rank each grid
by squared Euclidean distance from the original mean of its own half.
Break ties by earliest time. Use FP64 reductions then round stored
grids to FP32. Each exact grid is excluded from its remainder mean.
Random uses a fixed permutation per half and maze, common to the
two orders and packings, with NumPy default_rng(50103). Charge all
coordinates, the index map and any extra retained metadata. Report
encoder, selection, serialization, decoding and readout work separately
including timings. A two-level fixed split and ranking 16 positions
cannot establish long-sequence scaling or end-to-end speed.

## Decision

The unit is a maze. Score a success only when **both orders in both
packings** preserve all 56 requested frames, including the full board
and lamp. Count all 144 mazes in each stratum, even any direct misses.
Also report per-packing figures, both bursts, false changes among
idle frames, overlap, identities of lost objects and exact event
coverage by selected positions. A video must show the same saved
inputs and reconstructions, including the lamps and event order.

Adaptive qualifies with at least 80% in each stratum (116 of 144),
a lead of at least 20 percentage points on crowded mazes (29 cases)
over the strongest of Time, Random and Fixed there, and at most five
points loss on spread mazes (seven cases) versus the strongest of
those three there. These are practical pilot thresholds. Shifted
crowded histories need up to four event slots in one half, versus
two per half on spread histories. The test asks for a substantial
rescue with little penalty for reallocating. Call it negative if
Adaptive has no crowded advantage while the best control is below
80%, or scores below half on either stratum. Other shortfalls and
ceiling ties are inconclusive. A result applies to this one codec
and constructed event distribution. A follow-up would test mixed
moving histories, nuisance changes and relevance to prediction.
