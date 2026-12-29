# V487 · Can six visual slots preserve two brief changes in either order?

**Passed the slot test** · [Plan](../tasks/00502-cursor-patches.md)
· [Implementation](../dev/cursor_patches.py)
· [Verifier](../dev/cursor_patches_verify.py)
· Code `f40d49ef` · Complete · source `exp/vm-00487`

The adaptive split kept both events in every maze. The fixed split
matched it whenever the events fell in different halves. **An entire
lossless record already fits inside the reserved six-slot byte
budget.** This is evidence about where to spend a limited number
of slots. It does not show better use of bytes than lossless storage.

[Interactive comparison](/home/user/data/research/visual-motor-agent/exp_00487/comparison.html)
· [Video](/home/user/data/research/visual-motor-agent/exp_00487/videos/forecast.mp4)
· [Verified scores](/home/user/data/research/visual-motor-agent/exp_00487/out/verified.json)

## Setup

[V486](../00486-cursor-memory/README.md) failed before compression
when the cursor overlapped the goal. Keep the same 288 mazes,
including all 143 with overlaps. The full patch path recovered all
301,989,888 input pixels, all 572 overlapping pairs per packing and
every command. The original wrong-order and idle-copy controls
failed. The exact transport stores one retained frame and subsequent
changed 4 × 4 patches with their addresses. This bypasses the learned
codec. All histories were observed in full before selection.

Each history has a legal move followed by its reverse, two blocked
moves, and otherwise missed clicks. Rank four-frame groups by squared
pixel distance from their half's mean. Adaptive keeps the four
highest scores anywhere, Fixed takes two per half. Each also has
one averaged slot for each half's remaining groups. Score decoded
cursor, goal, walls and command over the same 56 frames. Require
every physical field in **both** orders and **both** alignments on
that maze. Complete recovery permits altered lamp speckle.

![Maze results by layout](images/accuracy.png)

## Results

| Policy | Crowded / 144 | Spread / 144 | Mean used bytes | Reserved bytes |
|---|---:|---:|---:|---:|
| Full | 144 | 144 | 10,958.5 | 65,552 |
| Two means | 0 | 0 | 5,880.8 | 8,208 |
| Six time intervals | 0 | 0 | 7,606.0 | 24,592 |
| Random | 0 | 0 | 8,638.3 | 24,592 |
| Fixed | 0 | 144 | 7,119.6 | 24,592 |
| Adaptive | 144 | 144 | 7,119.5 | 24,592 |

All 288 crowded histories passed Fixed in aligned packing. Every
one failed when the two bursts spanned four groups in the same
half. The fixed half can return at most three distinct groups.
Its cursor readout was still correct on all 16,128 affected frames,
but it missed 576 command lamps. Adaptive retained both orders for
all 143 mazes with overlap and 145 without. Full needed at most
11,056 actual bytes. A byte-limited system here could keep everything.

Direction lamps alone reveal when the rare bursts occur. This leaves
open the harder question of choosing important events when irrelevant
pixels change frequently. Test that next. These are memory reads,
with no navigation, prediction or Transformer training.

## Event retention and processing cost

Count event frames routed separately across both maze groups and
both orders, split by packing. Idle frame errors combine both
packings and include any incorrect field. Of the 1,902 idle errors,
1,874 had tied lamps and 28 showed a direction.
Times in seconds cover each policy's 1,152 histories on one CPU
thread, once, with other experiments active. Packing includes writing
and unpacking includes reloading. Additional consistency checks are
reported in the archived logs.

| Policy | Aligned / 4,608 | Shifted / 4,608 | Idle frame errors / 55,296 | Route | Pack | Unpack | Readout |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 4608 | 4608 | 0 | 0.000 | 1.037 | 0.770 | 0.952 |
| Mean | 0 | 0 | 0 | 0.226 | 0.147 | 0.144 | 0.120 |
| Time | 0 | 0 | 1902 | 0.359 | 0.399 | 0.325 | 0.348 |
| Random | 976 | 1096 | 0 | 0.230 | 0.401 | 0.329 | 0.352 |
| Fixed | 4608 | 4032 | 0 | 0.968 | 0.400 | 0.327 | 0.354 |
| Adaptive | 4608 | 4608 | 0 | 0.987 | 0.403 | 0.322 | 0.355 |

## Verification and reproduction

The independent parser checked payloads, routes, masks and all
physical readouts on CPU. The test suite passed 63 cases. The viewer
controls worked at seven screen widths from 320 to 1,440 pixels.
All 770 video frames decoded. Use the project environment and V486
archive. Require the [setup checks](../tasks/00502-cursor-patches.json)
before running the second stage.

```sh
work=$(mktemp -d)
make OUT="$work" test preflight
make OUT="$work" run
```
