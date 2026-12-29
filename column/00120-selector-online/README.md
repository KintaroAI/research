# c/00120 · Can single answers expose a hidden change in visual symbols?

**Complete · 2026-12-29** · Source `c/00120` (`2b9c119c`) · [Plan](../tasks/00111-selector-online.md) (`de2beb17`) · [Runner](../dev/selector_online.py) · [Makefile](Makefile)

**Yes for one noiseless permutation.** The selector identified
all 276 changes after **2–11 single answers** per change, with
a median of four. It changed the map exactly once in each
case, kept every unaffected symbol correct and made no changes
on stationary streams. The first contradiction revealed that a
change had occurred. The exact switch time could still be ambiguous.

Waiting for certainty about the map had a cost. Of 818 prediction
errors, **173 gave an answer that every surviving map ruled out**.
Guessing a new map earlier made fewer answer errors overall,
but temporarily disrupted unchanged symbols in 92 of 168
histories with any such symbols.

[Inspect individual questions and surviving maps](/home/user/data/research/column/exp_00120/001_selector_online/comparison.html) · [All histories](/home/user/data/research/column/exp_00120/001_selector_online/summary.json) · [Check every Wait error](/home/user/data/research/column/exp_00120/001_selector_online/support-events.json)

## One answer per image pair

[C119](../00119-selector-swap/README.md) identified a swap after
one complete table of 256 answers at a known change point.
Here each observation uses fresh images. The selector commits
to four symbol meanings, makes one prediction and then gets
**one** three-way answer.

Each board shows four striped markers and two symbols asking
which markers to compare. The [C113](../00113-patch-logic/README.md)
sender reads overlapping 16 × 16 patches on the 40 × 40 board.
The comparison reader gets two groups of four messages.
The [C115](../00115-all-endpoints/README.md) selector reads the
pictured symbols as addresses. The upper reader from step 48
of [C118](../00118-selector-rate/README.md) sees just the two
signed comparisons and their board roles. It answers **A only**
or **B only** when just that board has a disagreement, and
**Equal** when both comparisons agree. Every neural weight
stays fixed. The only learning is a permutation of the original
four addresses, shared between boards.

Use four fresh 192-question streams with the same four fitted
paths as C119. They share two trained visual systems. Each question
pairs requests from two different families chosen from horizontal,
vertical and diagonal. Each cross-family combination occurs eight times.
Each pair can appear in either order. Sample one independent
uniform marker assignment on each board. Each stream runs with
all 23 possible changes at observations 17, 68 and 124 and with
no change at each nominal time. This gives **276 changed
histories** and 12 stationary replays of four distinct streams.

Every pixel of a stream stays identical across alternatives.
Change only which corners the symbols mean when computing the
feedback. The old visual system scores the original addresses.
Each candidate key sends those addresses to a pair of corners
per board. Its forecast uses the frozen comparisons and upper
reader. Only the actual final label is revealed. The online
learner receives no labels for other assignments, no lower
answers and no cue about the new key. These histories reuse
the same four streams and are statistically dependent.

## When to change the key

| Method | How the next prediction is chosen |
|---|---|
| Wait | Keep the original key until a contradiction. From that answer onward, discard inconsistent maps. Keep predicting with the original key until exactly one map survives. |
| Timed | Start eliminating maps at the announced boundary. Include the original key. Apply the same rule for installing a unique map. |
| Eager | Detect as Wait does. When the current map fails, immediately try a survivor preserving as many old meanings as possible. Break ties in lexicographic order. |
| Fixed | Keep predicting with the old map. Ignore feedback. |

The primary rule required Wait to install the correct mapping
on every change within 24 labels, immediately upon unique
identification. It had to preserve unaffected meanings, install
no wrong maps and solve all final held tests. It also had to
make zero errors before the change or after identification. Timed
had to resolve all changes by 24 and Fixed had to fail in the
first 48 questions of every change.

### Earliest possible identification

Suppose the old map first disagrees at observation *d*. Before
that answer an unchanged history still fits, and the switch could
happen on the current observation. For a policy that must keep
the old predictions on **every** unchanged history, the first
contradiction therefore costs one mistake.

Once the contradiction arrives, the switch must already have
happened. Any new key consistent from *d* onward is possible.
Switching at *d* fits the entire earlier prefix. Any key contradicted
since *d* is impossible. This gives the exact candidate set
for the next prediction. The rule uses no list of scheduled
switch dates. The numerical check considered every possible
onset through the current observation.

## How long it took

Count labels from the switch through the revealing observation.
A newly selected map can help only on the **next** question.
The 95th percentile uses the smallest value reaching that
cumulative fraction. All 276 changes resolved by 12 labels,
also passing the 24-label deadline. Each score uses the prediction
made before revealing that answer.

| Event | Minimum | Median | 95th percentile | Maximum |
|---|---:|---:|---:|---:|
| First contradiction | 1 | 1 | 3 | 6 |
| Wait and Eager identify a unique key | 2 | 4 | 8 | 11 |
| Timed identifies a unique key | 2 | 4 | 6 | 9 |
| Eager starts using the correct key permanently | 1 | 4 | 7 | 9 |

Of 276 changes, 170 contradicted the old key immediately.
Timed identified the map earlier than Wait in 62 histories,
saving a total of 140 observations. They tied in 214.
Wait installed the map as soon as it was identifiable every time.
It made **zero mistakes in 32,721 following predictions**.
Eager sometimes guessed correctly in advance, settling earlier
than Wait in 127 histories.

The slowest case was start 11702, exchanging NW and SW at
observation 124. The original key gave five correct answers
before failing at 129. Timed identified the new key from
that sixth answer. Wait still had eight candidates. The next
five answers left four, two, two, two and finally one at 134.
Select **Slowest identification** in the replay.

## Answer quality and preservation

Compare the same first 48 post-change forecasts per history,
13,248 total per method. The full post-change histories include
34,040 forecasts. Each method made zero errors on the 18,952 earlier
predictions. All four methods kept every prediction and meaning
on unchanged streams, including Timed's nominal resets.

| Method | Errors in 48 | Errors through end | Wrong maps installed | Histories with a lost untouched symbol /168 |
|---|---:|---:|---:|---:|
| Wait | 818 | 818 | 0 | 0 |
| Timed | 728 | 728 | 0 | 0 |
| Eager | 639 | 639 | 363 | 92 |
| Fixed | 7,810 | 20,066 | 0 | 0 |

Fixed made 17–38 errors per 48. Timed saved 90 errors compared
with Wait across 51 histories and tied elsewhere. Eager made
179 fewer mistakes overall. It beat Wait in 145 histories, tied
in 84 and lost in 47.

The rows below regroup the same first 48 predictions by start,
switch observation and number of changed addresses. The last
column counts Eager histories with a lost unaffected address.

| Group | Histories | Latest Wait identification | Wait | Timed | Eager | Fixed | Eager losses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start 11601 | 69 | 8 | 213 | 189 | 159 | 1,980 | 25 |
| Start 11602 | 69 | 9 | 200 | 182 | 162 | 1,936 | 20 |
| Start 11701 | 69 | 10 | 204 | 187 | 159 | 1,974 | 23 |
| Start 11702 | 69 | 11 | 201 | 170 | 159 | 1,920 | 24 |
| Switch 17 | 92 | 9 | 261 | 234 | 208 | 2,634 | 24 |
| Switch 68 | 92 | 10 | 272 | 238 | 213 | 2,638 | 32 |
| Switch 124 | 92 | 11 | 285 | 256 | 218 | 2,538 | 36 |
| Two changed | 72 | 11 | 201 | 167 | 112 | 1,846 | 38 |
| Three changed | 96 | 9 | 273 | 251 | 228 | 2,854 | 54 |
| Four changed | 108 | 9 | 344 | 310 | 299 | 3,110 | — |

Eager installed a wrong key at least once on 236 histories.
Of 20,888 states with at least one unaffected symbol, 167 lost
one or more. Count from just before feedback at the switch
through the last update. Each corner was unchanged in 60
histories and 7,460 states. Eager misrouted NW in 7 states,
NE in 47, SW in 75 and SE in 65, totaling 194 of 29,840
symbol decisions. Its fixed tie order can favor particular
addresses. On two-symbol changes Eager also lost 144 of 17,904
ordered checks of the untouched pair. Wait, Timed and Fixed
lost none. Four-symbol changes offer no protection test.

### Which mistakes were avoidable?

We checked every Wait mistake by enumerating legal switch dates
using **only earlier answers**, allowing a switch at this very
step. On the 276 first contradictions the current step was
still a possible onset. On all 542 subsequent mistakes it
was impossible. A prior contradiction had already excluded
the unchanged history, and the model permits only one switch.

| Evidence before a mistaken prediction | Wait | Timed | Eager |
|---|---:|---:|---:|
| First contradiction of the original map | 276 | 276 | 276 |
| All surviving maps agreed on a different answer | 90 | 88 | 0 |
| Survivors disagreed but all excluded the emitted answer | 83 | 71 | 0 |
| The wrong answer still had support from a possible map | 369 | 293 | 363 |

**The 90 and 83 are disjoint mistakes.** Together they give
173 unsupported predictions. In 90 the survivors named exactly
one answer. In 83 they named two different answers and Wait
gave the third. Only the first group had a guaranteed correct
alternative. These mistakes occurred in 66 and 75 histories
respectively, with 15 histories containing both kinds and
126 containing either. A wrong answer among still plausible
outcomes need not have been inevitable.

For example, on start 11601 at switch 17, exchanging SW and SE
left two keys before observation 21. Both predicted B only.
Wait emitted Equal. In another history on the same pixels,
the original symbols NW, NE, SW, SE meant NW, SW, SE, NE.
Four keys were still possible at 21 and predicted A only or
B only. Wait again emitted Equal. The [prefix audit](/home/user/data/research/column/exp_00120/001_selector_online/support.py)
lists all legal dates and maps for each error in the
[recorded events](/home/user/data/research/column/exp_00120/001_selector_online/support-events.json).

## Fresh held scenes

At the end, score all combinations of the six requests on each
board with 24 new scene pairs, all 16 × 16 marker assignments
per scene and the two board roles exchanged. Held offsets have
odd sums and each placement appears twice per object. Online
offsets have even sums.

Wait, Timed and Eager passed **every** final check per history,
including 192 individual symbol addresses, 288 ordered pairs,
73,728 same-family and 147,456 cross-family answers and the
same counts for exchanged roles. Fixed on the 72 swaps and
36 double swaps got 43,008 and 67,584 right. On the other
168 changes it got 27,648 and 55,296. These totals repeat
the same held scenes with different maps.

## Evidence quality and costs

All [156 admission checks](/home/user/data/research/column/exp_00120/001_selector_online/evidence.json)
passed. The old C119 predictions were recovered exactly.
The fresh path preserved all four marker readings, pictured
addresses, ordered choices and comparisons per role. It gave
every upper answer and swapped-role result on all 36 online
candidate combinations and all held groups. In a separate fixture a swap
at observation two remained undetectable until observation four.
Wait made the expected first mistake,
then identified the correct key. Fixed missed 128 of 256
assignments. The stationary control made no errors.

For each cross-family question, two different maps cannot both
preserve both unordered pairs. A shared corner identifies one
address and the remaining three follow by elimination. If one
comparison changes, half the answers agree across all assignments.
If both change, the old and new XOR bits on each board are
independent. The two three-way answers agree with probability
3/8. All 635,904 pair comparisons in the setup agreed on either
96 or 128 of the 256 assignments. This supports the
[24-label bound](../tasks/00111-selector-online.md) under
independent marker draws, perfect predictions and one permutation.

Each online question used 32 patch calls, 12 lower comparisons,
four pictured symbol reads and 36 upper evaluations to form 24
candidate forecasts. The audit also scored all 36 role exchanges.
The implementation shared these results across histories. The
768 distinct observations supplied 18,432 candidate forecasts.
The selector retains a map index, a flag and 24 booleans in
addition to the fixed mapping table. The frozen cells have
920 lower, 474 selector and 467 upper parameters.

Replaying 288 histories per method on cached forecasts took
0.237 CPU seconds for Wait, 0.236 for Timed, 0.239 for Eager
and 0.083 for Fixed, including trace collection. The main run
took 1.98 CPU seconds and 2.07 wall seconds with one compute
thread. These times exclude qualification and the separate
audit. A deployed Fixed predictor could skip the alternatives.

## Self-review and reproduction

The first setup checker expected an extra axis when reading a
single request. It stopped before admission. After correcting
the [checker](../dev/check_selector_online.py), the original
measurements verified. A clean setup produced 53 byte-identical
data and evidence files. The [first attempt](/home/user/data/research/column/exp_00120/001_selector_online/setup-initial/audit_attempts/setup-initial.log)
is retained. No threshold or scoring target changed.

A separate NumPy implementation by the same author reconstructed
the [setup](/home/user/data/research/column/exp_00120/001_selector_online/setup_verified.json)
and [main comparison](/home/user/data/research/column/exp_00120/001_selector_online/run_verified.json).
It checked 221,184 online predictions, 222,336 map states and
41,582,592 held answers per role order over the 188 distinct
start, target and final-map combinations. All 78 tests passed,
including [seven new tests](../dev/test_selector_online.py).
Chromium checked the [offline viewer](../dev/selector_online_view.py)
on all 1,152 histories and widths from 320 to 1,280 pixels.

Run `make test verify view` here for the archive. For a separately
authorized repeat use a new absolute `OUT` throughout, run
`make setup`, admit its evidence with the [pinned specification](../tasks/00111-selector-online.json)
and run `make run verify view`. The [run record](/home/user/data/research/column/exp_00120/001_selector_online/run.json)
gives software and source hashes. The closed exam stayed sealed.

These readers were reliable before the change, the set of
possible maps was small and known, and all answers were
noiseless. A single unexpected error or another switch could
eliminate the correct map permanently. A next test could keep
Wait's address rule and use unanimous forecasts during ambiguity,
measuring any disagreement between the answer returned and
the active route. That policy remains untested.
