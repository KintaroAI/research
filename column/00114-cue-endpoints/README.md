# c/00114 · Can a visual request teach a tiny cell which patches to compare?

**Complete · 2026-12-29 · Inconclusive** · Source `c/00114` (`3e6d9261`) · [Plan](../tasks/00105-cue-endpoints.md) (`c2f2e78a`) · [Runner](../dev/cue_endpoints.py) · [Makefile](Makefile)

**One start learned every address. The other answered every side
correctly only when we restricted its choices to sides.** With all six
pairs available, start 11401 got all 15,360 side and 7,680 diagonal
answers right. Start 11402 fell to 75% in both groups. For either
diagonal request it read NW and SE. Exchanging the two requests changed
zero of the 3,840 answers that needed to change.

[Try the failing request](/home/user/data/research/column/exp_00114/001_cue_endpoints/comparison.html)
and check **Allow sides only**. The same two cue images and the same
weights now give the right answer. Switch starts to see a reader that
succeeded with the larger choice set.

[Results](/home/user/data/research/column/exp_00114/001_cue_endpoints/summary.json) · [Audit and restricted replay](/home/user/data/research/column/exp_00114/001_cue_endpoints/run_verified.json) · [Training log](/home/user/data/research/column/exp_00114/001_cue_endpoints/run.log)

## Learning connections from the final answer

Keep [C113](../00113-patch-logic/README.md)'s two fitted cells frozen.
One reads overlapping 16 × 16 windows on a 40 × 40 image of four
striped markers. It writes a 4 × 4 plane of three-number messages.
The other reads two 2 × 2 groups of messages and predicts whether
the two markers differ. Use C113 Contrast as primary and C113 Linear
with its own fitted receiver as a control. Reuse starts 11301 and
11302 respectively with the new starts 11401 and 11402.

Add a **474-parameter cell** shared across two pictured cues. Each
cue is a separate 16 × 16 tile with a 4 × 4 black and white symbol.
The white half can be on top, bottom, left or right. Each symbol
names one corner of the board. Use a different key on each start.
The cell sees one tile at a time. It receives no marker image, cue
identity, address label, request index or pair label.

The design follows C113's six-number state and two cross-attention
blocks. Each uses two queries over the 256 pixel tokens and a width-ten
ReLU network. Start the first queries with opposite intensity biases
of magnitude five. Output four address scores per symbol. To score
a pair, add the first symbol's score at the first address to the
second symbol's score at the second. Always use distinct addresses.

- **Practice** offers eight ordered side routes covering the four
  sides in both directions. Score all eight. Compute the four frozen
  XOR probabilities once per board. Average them with softmax weights
  over the ordered choices. Fit the cue cell by negative log likelihood
  of the requested answer. The board reader uses canonical pair order,
  so reversing the endpoints leaves the answer unchanged.
- **Test** offers all 12 ordered routes on every query. The selector
  receives no indication whether a side or a diagonal was requested.
  It commits to a single highest-scoring ordered pair. Gather only those
  two groups for the frozen receiver. Record both its binary decision
  and the selector's route. No diagonal requests, candidate evaluations
  or labels were used in fitting.

Each scene supplies one background, four marker placements and four
independent symbol tiles. Render all 16 assignments of the markers,
then give every requested pair on the same image. Markers and cues
both use offset sums of even parity for training and odd parity for
testing. In 120 held scenes each of 12 new placements appears ten
times per marker and per symbol. Each cue pair occurs with eight
matching and eight differing marker assignments per scene. One
routing decision per request and scene applies to all 16 boards.
The repeated answers are dependent.

## Did the inputs and controls work?

The [96 setup requirements](../tasks/00105-cue-endpoints.json) used
26 even and 24 odd scenes separate from training and testing. Each
permitted placement appeared twice per marker and symbol. With the
known cue weights, subtract the centers of dark and light using
intensity biases ±8 and map the resulting directions to the correct
addresses. Every symbol was readable. Each marker survived all four
overlapping windows using C113's first-channel thresholds. The four
frozen paths got all **38,400** ordered requests right. The weakest
ordered pair × input group scored 104/104 or 96/96 by parity. Each
single marker flip changed exactly the incident answers.

[Evidence](/home/user/data/research/column/exp_00114/001_cue_endpoints/evidence.json)
included exact fixed, majority and exchanged controls by request family
and separate checks for changed and unchanged answers. The [NumPy check](/home/user/data/research/column/exp_00114/001_cue_endpoints/setup_verified.json)
agreed on all 76,800 ordinary and exchanged decisions before
[admission](/home/user/data/research/column/exp_00114/001_cue_endpoints/admit.log).

## What the selector learned

Run 512 Adam updates at 0.005 with four fresh scenes per update.
Each start saw 32,768 images and 262,144 comparison answers per arm.
Score the best allowed route before each update. Evaluate all saved
checkpoints after the four fits finish. Contrast and Linear had
identical counts at every checkpoint. Addresses count individual
tiles. Whole images require all 12 answers right.

| Start | Updates | Addresses / 480 | Ordered sides / 960 | Ordered diagonals / 480 | Side answers / 15,360 | Diagonal answers / 7,680 | Whole / 1,920 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11401 | 0 | 60 | 6 | 0 | 8,896 | 3,840 | 262 |
| 11401 | 16 | 110 | 38 | 42 | 8,912 | 4,336 | 318 |
| 11401 | 64 | 220 | 258 | 100 | 11,632 | 4,640 | 502 |
| 11401 | 256 | 480 | 960 | 480 | 15,360 | 7,680 | 1,920 |
| 11401 | 512 | 480 | 960 | 480 | 15,360 | 7,680 | 1,920 |
| 11402 | 0 | 120 | 50 | 48 | 8,896 | 4,240 | 316 |
| 11402 | 16 | 220 | 188 | 148 | 11,056 | 5,024 | 500 |
| 11402 | 64 | 240 | 240 | 240 | 11,520 | 5,760 | 480 |
| 11402 | 256 | 240 | 240 | 240 | 11,520 | 5,760 | 480 |
| 11402 | 512 | 240 | 240 | 240 | 11,520 | 5,760 | 480 |

The registered decision required both Contrast starts to pass at 512.
For each family require at least 99% correct answers and ordered routes,
95% in every ordered pair × input group and a 20-point lead over both
fixed controls. Also require 99% individual addresses, 96% whole images,
perfect Oracle, 48–52% with exchanged cues and at least 98% response
on changed targets. The weakest 480-example group scored 480 on 11401
and 240 on 11402. **Only 11401 passed.**

| Final control | Sides / 15,360 | Diagonals / 7,680 |
|---|---:|---:|
| Oracle on each path | 15,360 | 7,680 |
| Fixed top edge | 9,600 | 3,840 |
| Best cue-blind answer per image and family | 9,600 | 5,760 |
| Exchange · 11401 | 7,680 | 3,840 |
| Exchange · 11402 | 7,680 | 5,760 |

The cue-blind ceiling grants the evaluator knowledge of which family
was requested and the true majority among its answers. Exchange
switches top with bottom, left with right and one diagonal with the
other, preserving cue frequencies. Half of targets change. Start
11401 responded to all 7,680 side and 3,840 diagonal changes. Start
11402 responded to 3,840 side and zero diagonal changes. Both starts
preserved all answers that should stay the same under the exchange.

## Why the training score was misleading

Start 11402 made **4,256** mistakes in practice versus 13,584 on
11401, with either sender. Its last practice error was at update
50 versus 112. A diagnostic after fitting reinstated the original
candidate list on exactly the same held side requests. Both starts
then selected all **960/960 unordered pairs** and solved every side.
On 11402 only 720 choices had the correct order. Removing the
restriction reduced its correct unordered side choices to 480 and
ordered choices to 240.

On that start the top and bottom requests both went to NW–SE when
diagonals could win. The left side was correct. The right side had
its addresses reversed. Both diagonal requests also went to NW–SE.
These choices held across all 120 scenes and both senders. The
restriction had hidden errors in individual address scores. This
replay isolates which routes became available at test. It leaves
open whether a different training choice set would fix learning.
A proposed next comparison includes all candidate pairs during
training while keeping the same four requested sides and answers.

## Cost, audit and scope

Training ran on one RTX 3090. The two starts took 6.55 and 6.16 s
with Contrast and 5.21 and 5.08 s with Linear, excluding held scoring
and weight files. Frozen parameters numbered 920 and 1,224 respectively.
The optimizer kept 967 scalars including counters. Peak allocated CUDA
bytes during training were 80,807,424 and 70,278,656 respectively.
Four comparisons per board were available in practice. At test each
request used two cue calls and one selected comparison.

The [separate checker](../dev/check_cue_endpoints.py) rebuilt the
inputs and both stages in NumPy and verified all **57,600** ordered
choices and **921,600** ordinary and exchanged binary answers across
the five checkpoints, four fits and 120 scenes. The [first audit](/home/user/data/research/column/exp_00114/001_cue_endpoints/first-verify.log)
stopped because six copies of one near-zero address score differed
from the double precision reconstruction by 0.0000135, beyond the
elementwise tolerance. We retained those flags and checked every
address winner and every pair winner exactly. The gap to second place
exceeded twice the maximum score discrepancy for single addresses and
four times for pairs at every checkpoint. The affected fit's final
minimum pair gap was 2.666. No predicted choice or decision differed.
No refitting or change to the decision gates. The same author wrote
both implementations. [Tests](../dev/test_cue_endpoints.py) include
a reversed order that preserves all answers and an independent check
of the marginal likelihood. All [43 tests](/home/user/data/research/column/exp_00114/001_cue_endpoints/test-final.log)
passed. The [offline viewer](../dev/cue_endpoints_view.py) also passed
[local browser checks](/home/user/data/research/column/exp_00114/001_cue_endpoints/browser.log).

The symbol locations, quadrant boundaries, address vocabulary, XOR
receiver and candidate list are supplied. All marker assignments and
each individual symbol were practiced. Starts differ in symbol key,
initial weights, frozen backbone and scenes. These data cannot
identify which caused the split. A single successful start is evidence
of feasibility on this setup. Reliable routing remains unresolved.

## Reproduce

Use the C113 virtual environment and archived weights listed in the
[specification](../tasks/00105-cue-endpoints.json). The [run manifest](/home/user/data/research/column/exp_00114/001_cue_endpoints/run.json)
gives versions, runner digest and device. From this directory,
`make test verify view` checks the archive and regenerates the replay.
For a separately authorized run, export a fresh `OUT`, run `make setup`,
admit the evidence under the [lab protocol](../../LAB.md#admit-one-proposal),
then run `make run verify view` with the same output path.
