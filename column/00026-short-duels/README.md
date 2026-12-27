# c/00026 · Can the prediction switch before a connection retires?

**Complete · 2026-12-27** · Source `c/00026` · [Plan](../tasks/00017-short-duels.md) · [Model](../dev/short_duels.py) · [Makefile](Makefile)

**The correct cue took over in time, but it still used the wrong inputs.**
In the two clean, fully visible shortcut tests Duel first predicted through
A/B on scenes 53 and 59 after the shift. Correct connections took 76 and
106 updates to settle. Both missed the 64-update limit. We stopped before
the planned 2% noise test.

[Inspect each switch](/home/user/data/research/column/exp_00026/001_duels/comparison.html) · [Scores and decisions](/home/user/data/research/column/exp_00026/001_duels/summary.json) · [Messages, marks and clean tests](/home/user/data/research/column/exp_00026/001_duels/evidence.json)

In the default view, step back one scene to see A/B win the duel at 1,332.
It starts predicting at 1,333. The A-first direction still favors cells
2 and 3. Jump to **Duel stable** to see cells 1 and 2 take over at 1,356.
E/F remains available until scene 1,571.

## A short contest and a long memory

The puzzle and local learning come from [Column 25](../00025-noisy-feedback/README.md).
Each scene contains six markers in a new order and six visible fair bits.
A before B calls for AND of cells 1 and 2. In the hidden version, a fresh
invisible bit replaces cell 2 in the target. B first calls for NAND of
cells 3 and 4. E/F mimics A/B with probability 7/8 or perfectly for 1,280
scenes. The last 512 scenes use uniform marker orders. We tested clean
feedback and 18 scheduled flips of the one returned correctness bit.

Each method asks the leading cue and a rotating challenger to predict before
feedback. Each can query up to four spatial pairs. Only the leader's answer
goes to the world. From the feedback and that answer both active banks infer
the reported outcome. They retain the same lifetime counts and retire a
receiver if every two-input rule contradicts at least `3 + floor(n / 32)`
of its n observations. The threshold was chosen with 1% noise in mind.

Cues rank by number of viable directions, then by number with complete
two-input rules. **Votes** breaks ties in a fixed order favoring E/F.
**Duel** keeps its incumbent while tied for best. If a tied challenger
disagrees and feedback favors it twice within 64 scenes, it predicts
starting next scene. Both cues must tie for best before and after each
counted update. A lost disagreement, loss of top rank or a new incumbent
clears the relevant marks. No past scenes are retained by the learner.

## Gate 1 · Imperfect shortcut

All eight comparisons passed. The largest penalty was 37 extra mistakes
over 1,792 scenes, within the 53-error allowance. Neither method made a
mistake in the last 512 fully visible scenes on either seed or feedback
condition. Both made 68 and 70 errors on the corresponding hidden cases.

Paired cells throughout show **Votes / Duel**. Stable is the first update
after which A/B and its correct complete visible tables remained selected,
with the hidden direction empty where applicable. Unique is when A/B became
the only cue with any surviving direction. The last column counts Duel
promotions, with those going to a cue other than A/B in parentheses.

| Seed | Input 2 | Flips | Stable | E/F retired | Unique | Total errors | Pair messages | Promotions |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Visible | 0 | 774 / 826 | 1112 / 911 | 1112 / 911 | 248 / 285 | 6592 / 6383 | 1 (1) |
| 0 | Visible | 18 | 752 / 737 | 861 / 641 | 861 / 857 | 296 / 289 | 6326 / 6287 | 0 (0) |
| 0 | Hidden | 0 | 868 / 695 | 868 / 542 | 868 / 729 | 427 / 418 | 5689 / 5531 | 1 (0) |
| 0 | Hidden | 18 | 820 / 735 | 212 / 240 | 820 / 793 | 442 / 437 | 5671 / 5620 | 1 (1) |
| 1 | Visible | 0 | 864 / 617 | 810 / 1291 | 986 / 1291 | 263 / 223 | 6523 / 6770 | 0 (0) |
| 1 | Visible | 18 | 776 / 664 | 529 / 728 | 860 / 1029 | 294 / 241 | 6454 / 6523 | 1 (0) |
| 1 | Hidden | 0 | 715 / 776 | 276 / 350 | 719 / 782 | 434 / 443 | 5547 / 5648 | 5 (2) |
| 1 | Hidden | 18 | 704 / 699 | 240 / 685 | 704 / 736 | 466 / 433 | 5427 / 5605 | 0 (0) |

All led with A/B at scene 1,280 and used it on the first subsequent scene.
Its directions already had the correct inputs. Cue switches across the
eight runs fell from 522 to 330.

## Gate 2 · Perfect shortcut

Duel made fewer mistakes in all eight final stretches. Across 2,048
predictions per dose, mistakes fell from 280 to 184 with clean feedback
and from 253 to 191 with 18 flips per run. Every noisy case met the
128-update deadline. Two clean ones missed theirs.

Times in the table are relative to scene 1,280. First counts the scene
on which A/B actually predicted. Stable counts completed updates, so it
can precede First by one. E/F was always the last alternative eliminated.

| Seed | Input 2 | Flips | First | Stable | E/F retired | Last 512 errors | Total errors | Pair messages | Promotions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | Visible | 0 | 104 / 53 | 142 / **76** | 222 / 291 | 39 / 20 | 69 / 50 | 7222 / 7281 | 1 (0) |
| 0 | Visible | 18 | 96 / 75 | 151 / 84 | 231 / 261 | 35 / 26 | 63 / 54 | 7200 / 7192 | 2 (1) |
| 0 | Hidden | 0 | 69 / 4 | 68 / 3 | 68 / 68 | 90 / 70 | 444 / 419 | 6031 / 6014 | 2 (1) |
| 0 | Hidden | 18 | 58 / 4 | 57 / 3 | 57 / 58 | 85 / 70 | 430 / 417 | 5856 / 5923 | 3 (2) |
| 1 | Visible | 0 | 128 / 59 | 153 / **106** | 212 / 280 | 50 / 22 | 73 / 45 | 7312 / 7392 | 1 (0) |
| 1 | Visible | 18 | 103 / 50 | 139 / 104 | 191 / 232 | 38 / 21 | 61 / 44 | 7235 / 7291 | 1 (0) |
| 1 | Hidden | 0 | 104 / 1 | 103 / 61 | 103 / 99 | 101 / 72 | 449 / 423 | 6002 / 5958 | 3 (1) |
| 1 | Hidden | 18 | 92 / 4 | 91 / 61 | 91 / 66 | 95 / 74 | 439 / 437 | 5967 / 5865 | 3 (1) |

On seven matched E/F starts, Duel stabilized sooner in every case. In
the remaining case, seed 1 hidden with clean feedback, Duel already favored
A/B at 1,280. It briefly promoted E/F at 1,337 and returned to A/B at
1,341. That case cannot establish faster recovery from the same starting cue.

At the shift both methods had cells 3 and 4 in the B-first direction and
an empty A-first bank when H was hidden. In every visible run, A/B had
the wrong A-first pair. Both methods favored 2+3 on seed 0, and 5+6
or 3+5 on seed 1 with clean or corrupted feedback respectively. On the
two clean runs, when Duel first predicted through A/B its A-first choices
were still wrong at 2+3 and 4+6. The slower spatial choice explains why
the deadline was missed even after the correct cue had won.

## Limits and checks

Duel reduced cue switches from 240 to 164 across the perfect shortcut runs.
Six of its 16 promotions there went to other cues. It also changed who kept
predicting on ordinary ties and therefore which receivers got evidence.
This comparison cannot isolate the effect of requiring two wins. Each run
used 1,792 external bits and at most eight pair messages per scene. We used
two seeds on one puzzle and stopped before testing 36 flipped bits.

Both methods passed every final exhaustive check, with A/B the sole viable
cue and only the correct visible pairs. Visible tests scored 46,080/46,080.
With H hidden, A-first scored 34,560/46,080 and B-first 46,080/46,080.
The next bottleneck to test is selecting a spatial pair inside a surviving
cue before every rival pair has accumulated enough errors to retire.

Run `make test run verify OUT=/tmp/column26` with Python 3.10+ on a CPU and
a new or empty directory. All [11 tests](../dev/test_short_duels.py) passed.
All 16 Votes traces and decisions reproduced Column 25. The [independent
recount](../dev/verify_short_duels.py) reconstructed wins and losses from
bounded windows, checking 57,344 scenes, 14,400 receiver states, 202,337
messages and 15,482,880 test answers. The [offline viewer](../dev/short_duels.html.in)
was checked at four widths against 4,416 displayed cue and pair states.
Repeated runs produced identical artifacts. The archived files passed
checksum verification and a fresh independent recount.
