# c/00042 · Learning where to split a stream of moves

**Complete · 2026-12-27** · Source `c/00042` (`366fbc00`) · [Plan](../tasks/00033-learned-cuts.md) · [Parser](../dev/piece_parser.py) · [Learner](../dev/learned_cuts.py) · [Reproduce](Makefile)

**Learning where to split the moves accelerated discovery.** Across two
streams, the parser got every boundary right on 2,141/2,147 first-seen
sequences with multiple legal splits (99.72%). A uniform random split
got 187 right (8.71%). After 64 trials per cue, the downstream learner
had found 12/12 correct effects with learned boundaries versus 2/12
with random boundaries. **The final scores tied.** Both reached 12/12
by 640 trials and solved all 4,608 longer tests after 1,280 trials.

[Interactive comparison](/home/user/data/research/column/exp_00042/001_learned/comparison.html) · [Scores](/home/user/data/research/column/exp_00042/001_learned/summary.json) · [Trial archive](/home/user/data/research/column/exp_00042/001_learned/evidence.json) · [Audit log](/home/user/data/research/column/exp_00042/verify.log)

Open the viewer on seed 0, cue 0, trial 3. Both searches saw the same
13 moves and six possible splits. Learned placed all five interior cuts
correctly. Uniform missed all five.

| Split | Moves |
|---|---|
| Original and Learned | `AAB AB BA BA BA AB` |
| Uniform | `AA BA BB AB AB AAB` |

## What the learner knew

[C39](../00039-recursive-actions/README.md) discovered operations made
of several earlier operations. [C40](../00040-group-boundaries/README.md)
shuffled the lengths of those earlier calls. Enough useful boundaries
survived to allow perfect transfer. [C41](../00041-shifted-cuts/README.md)
moved every interior cut and solved only 384/4,608. Can recurring pieces
in the raw actions supply useful boundaries without seeing the original
dictionary or any reward?

We used the two open C41 streams, each with 1,280 trials shared by six
cues. A rotates a 6×6 tile a quarter turn clockwise, B reflects it left
to right and C reads a marked location as a button. Each trial contained
six earlier calls. A hidden sequence of two or three calls was replaced
by a target effect. The simulator reported one bit per cue indicating
whether the final button stayed the same. The six cues pair the two
widths with three effects, A, B and the half turn AA.

The parser sees the complete A/B string for the current trial, the trial
edges, **six pieces** and allowed lengths **two or three**. It has all
12 possible spellings, initially tied with one count each. It receives
no original symbols, interior cuts, cue, target, board, success bit or
future sequence. Each decision is final and shared by the six cues.

1. **Learned** finds the split with the largest product of the six piece
   counts from earlier trials. The dynamic program tracks how many pieces
   and primitive moves have been consumed. **Uniform** gives all pieces
   equal scores. Both draw uniformly among tied maxima using the same
   random integer per trial. There are at most 20 legal splits.
2. After choosing, both compute the expected number of occurrences of
   each piece across all legal splits, weighted by their products.
   Forward and backward sums give the update, rounded to the nearest
   1/65,536 count with halves up. Uniform ignores these counts when
   choosing. An early mistake never becomes the sole training example.
3. Independently for each cue, the learner counts every contiguous window,
   pools by board effect and number of calls, then ranks the classes by
   Pearson correlation with success. Only observed classes can win.
   The parser cannot see these scores. All board maps come from frozen
   primitive links. The four earlier controls come from C41 and were
   checked again. We made no new simulator queries.

## Recovery before feedback

Each pair below gives Learned / Uniform, accumulated through the named
trial on both seeds. A fresh example is the first appearance of that raw
string **within its stream** with more than one legal split. A retained
span has both hidden endpoints and the original number of calls.

| Trials per stream | Exact on fresh | Fresh total | Exact on all | Interior cuts found | Hidden spans retained |
|---:|---:|---:|---:|---:|---:|
| 64 | 117 / 12 | 123 | 122 / 16 | 628 / 329 | 750 / 294 |
| 256 | 479 / 49 | 485 | 506 / 63 | 2,548 / 1,392 | 3,054 / 1,275 |
| 640 | 1,153 / 103 | 1,159 | 1,274 / 141 | 6,388 / 3,402 | 7,662 / 3,008 |
| 1,280 | 2,141 / 187 | 2,147 | 2,554 / 276 | 12,788 / 6,695 | 15,342 / 5,794 |
| Final denominator | 2,147 | | 2,560 | 12,800 | 15,360 |

The planned first-appearance test passed on both seeds, 1,079 versus 85
of 1,083 on seed 0 and 1,062 versus 102 of 1,064 on seed 1. Both arms
got all 66 length-forced sequences right, including eight repeats.
On the other 347 repeats they got 347 versus 23. Learned retained
2,067/2,070 successful spans versus 755 for Uniform. Uniform therefore
had useful evidence even when the entire split was wrong.

**Retrospective check.** Learned missed trials 1, 2, 4 and 7 on seed 0
and trials 1 and 3 on seed 1. Its only tied maximum was the first trial
of each seed. After update eight on each seed the actual four spellings
(`AB`, `BA`, `AAA`, `AAB`) strictly outranked the other eight and stayed
ahead. Their share of the counts rose from 86.28% / 84.26% at 64 to
98.01% / 97.44% at 1,280. The first length-forced split occurred on
trial 6 / 15. On seed 1 the last mistake preceded that first forced
example by 12 trials. These checks used the hidden dictionary only
after the decisions were recorded.

## What the operations learned

Counts are correct effects out of six on seed 0 / seed 1. Aligned uses
original calls, Recut shuffles the six lengths, Shifted moves every
interior cut and Flat uses individual moves. Recut samples the same
distribution of cuts as Uniform with a different random draw.

| Trials per cue | Learned | Uniform | Aligned | Recut | Shifted | Flat |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 6 / 6 | 0 / 2 | 6 / 5 | 2 / 4 | 0 / 1 | 1 / 4 |
| 256 | 6 / 6 | 4 / 3 | 6 / 6 | 4 / 3 | 0 / 1 | 4 / 4 |
| 640 | 6 / 6 | 6 / 6 | 6 / 6 | 6 / 6 | 0 / 1 | 3 / 4 |
| 1,280 | 6 / 6 | 6 / 6 | 6 / 6 | 6 / 6 | 0 / 1 | 4 / 3 |

Learned passed the planned early test, ahead by two and three cues at
256 without a final loss. Requiring both the effect and the original
call count gives 12/12 throughout for Learned and 1, 7, 11 and 12 for
Uniform. Neither new arm had tied winning correlations. Uniform selected
a single call twice at 64 and twice at 256. Learned never did.

One extra correct choice over Aligned at 64 is weak evidence. On seed 1,
cue 0, both gave the intended three-call half turn the same correlation
of 0.4325. With just two early splits changed, a two-call competitor
scored 0.3412 under Learned versus 0.4475 under Aligned. The difference
disappeared by 256.

After 1,280 trials we froze each winning map g and tested it before the
reader C, then inside guC and wgC using two frozen earlier calls. Each
cue used the same 192 tiles per seed. Every correct effect contributes
384 longer answers. There are 384 distinct layouts and three target
effects across the two seeds. The 4,608 answers are dependent.

| History | Isolated / 2,304 | Longer / 4,608 | Longer half turns / 1,536 |
|---|---:|---:|---:|
| Learned | 2,304 | 4,608 | 1,536 |
| Uniform | 2,304 | 4,608 | 1,536 |
| Aligned | 2,304 | 4,608 | 1,536 |
| Recut | 2,304 | 4,608 | 1,536 |
| Shifted | 192 | 384 | 384 |
| Flat | 1,344 | 2,688 | 768 |

Both new arms got all 6,912 intermediate boards and 6,912 intended
donor answers correct when tested across the three contexts. Full
recovery passed. The planned final lead of at least one cue per seed
was inconclusive because both reached the ceiling.

## Work, limits and next test

Each new arm visited 27,090 / 26,896 legal edges per pass on seeds
0 / 1, with one maximum search, one forward sum and one backward sum.
Per seed each arm composed 26,880 window maps without caching (21 per
trial shared by six cues) and updated 368,640 rows (48 per cue per
trial, including zeros). Learned used 6 / 6 distinct piece types,
46 / 45 observed score classes and 2,416 / 2,410 distinct window strings.
Uniform used 11 / 11, 48 / 48 and 6,551 / 6,493 respectively. The search,
window and update counts match. Tie handling, storage and elapsed time
can differ.

The generator uses just four spellings and none is a prefix of another.
Knowing that dictionary makes the split unambiguous. Trial edges, the six
slots and the two possible lengths also constrain the problem. The tests
demonstrate early reuse under those conditions. They leave open whether
the learner can discover useful units on an unbroken stream or with
overlapping spellings.

**Next proposal.** Hide the number of pieces while keeping trial edges
and lengths two and three. Compare all legal counts under the same
count prior. Normalize piece scores when comparing different counts.
Report count errors, exact splits on fresh sequences, work and early
operation recovery separately. The generator still uses six pieces
throughout, so varying the true count would be a later test.

## Verification

Use `make test verify` in this directory with the existing archive, or
`make run verify OUT=/tmp/c42-fresh` with a fresh output path and the
original C41 files under `~/data/research/column/exp_00041/001_shifted/`.
CPU Python 3.12.3 and NumPy 2.4.2. Eleven focused tests passed. The
[independent audit](../dev/verify_learned_cuts.py) enumerated every
legal split to reproduce all 5,120 choices and checkpoint weights. It
checked both input digests, earlier controls, success bits, 288 checkpoint
rankings, frozen interventions and budget counts. A fresh run reproduced
both JSON files, the viewer and checksums byte for byte. Chromium
checked 576 settings at each of three widths. The closed exam stayed sealed.
