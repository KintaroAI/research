# c/00043 · Inferring how many action groups a trial contains

**Complete · 2026-12-27** · Source `c/00043` (`d28efd61`) · [Plan](../tasks/00034-unknown-count.md) · [Parser](../dev/count_parser.py) · [Learner](../dev/unknown_count.py) · [Reproduce](Makefile)

**Hiding the group count made exact recovery harder. The learner still
solved all 4,608 transfer tests.** On first appearances, it inferred
the correct count on 79.64% and the entire split on 62.09%. The
matched random control got 34.15% and 3.49% and solved 1,536 transfers.
The weaker seed recovered only 43.08% of fresh splits. Many of its
mistakes left the operation that mattered intact.

[Interactive comparison](/home/user/data/research/column/exp_00043/001_count/comparison.html) · [Scores](/home/user/data/research/column/exp_00043/001_count/summary.json) · [Trials](/home/user/data/research/column/exp_00043/001_count/evidence.json) · [Independent checks](/home/user/data/research/column/exp_00043/verify.log)

The viewer opens on seed 0, trial 8. The model assigned six groups
41.82%, just ahead of seven at 36.53%. Switch to seed 1, trial 642
for a mistake with the right count.

| Trial | Original | Inferred |
|---|---|---|
| Seed 0, trial 8 | `AB BA BA BA AAA AAB` | `AB BA BA BA AAA AAB` |
| Seed 1, trial 642 | `AB AB AAA AB AAA AB` | `AB AB AA AAB AA AAB` |

## What changed from C42

[C42](../00042-learned-cuts/README.md) supplied six slots. Here both
parsers received the complete A/B string for one trial and the rule
that a piece contains two or three moves. Every observed length admits
multiple counts. Neither parser received a slot count, the original
dictionary, interior cuts, tiles, cues, outcomes or future inputs.

We reused both open C42 streams. The generator always used **six**
calls drawn from `AB`, `BA`, `AAA` and `AAB`. A rotates the marked tile
90° clockwise and B reflects it left to right. For each of six cues
the simulator had replaced two or three adjacent calls with a quarter
turn, a reflection or a half turn. The learner gets a success bit when
the final button stays the same. All six cues share one parse per trial.
No new simulator queries were made.

- **Infer** starts with a unit count for all twelve spellings. For each
  possible count it averages the likelihood over every legal pattern of
  lengths. The likelihood of a split is the product of its spelling
  probabilities, each normalized among pieces of the same length.
  Choose the most probable count, then its most probable split.
- **Blind** uses uniform spelling probabilities. Both arms start with
  equal priors over feasible counts and, within a count, length patterns.
  For n moves all patterns initially have likelihood 2⁻ⁿ. Blind therefore
  draws a uniform count, then a uniform split given that count. Both
  arms use the same two random integers for ties on each trial.
- **After choosing**, both add expected spelling uses across all counts
  and all splits given the earlier learned counts. Blind ignores these
  updates when choosing. The sums and decisions use exact arithmetic,
  with expected increments rounded as in C42. No decision is revised.

The unchanged learning rule ranks contiguous windows by correlation of
their occurrence counts with the success bit for that cue. It pools
windows with identical tile effects and numbers of calls. Only observed
classes can win. The low-level maps stay frozen.

## Did the parser recover the count and boundaries?

First appearances are measured within each seed, before that example's
update. Both planned comparisons passed on both seeds.

| Seed | Fresh paths | Infer count | Blind count | Infer exact | Blind exact |
|---|---:|---:|---:|---:|---:|
| 0 | 1,107 | 952 | 375 | 896 | 37 |
| 1 | 1,098 | 804 | 378 | 473 | 40 |
| Both | 2,205 | 1,756 | 753 | 1,369 | 77 |

On the 2,147 fresh paths of lengths 13–17 that formed C42's primary
test, Infer got 1,311 exact (61.06%) versus **2,141 (99.72%) with the
count supplied**. Blind got 61 versus 187 with the count supplied.
The 58 other fresh paths were forced in C42. Infer got all 58 correct
here too. Of 355 repeats Infer got 233 right and Blind got 10 right.

Cumulative totals below give Infer / Blind. The first table separates
fresh decisions from all trials. Under and over count all trials.

| Trials per seed | Fresh paths | Fresh count right | Fresh exact | Under | Over | All exact |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 127 | 69 / 53 | 41 / 4 | 21 / 28 | 37 / 46 | 41 / 5 |
| 256 | 499 | 334 / 169 | 207 / 10 | 56 / 136 | 114 / 201 | 211 / 12 |
| 640 | 1,192 | 903 / 385 | 666 / 35 | 90 / 345 | 216 / 519 | 718 / 37 |
| 1,280 | 2,205 | 1,756 / 753 | 1,369 / 77 | 150 / 639 | 362 / 1,041 | 1,602 / 87 |

| Trials per seed | Original cuts found | Cuts proposed | Hidden spans kept | On successes |
|---:|---:|---:|---:|---:|
| 64 | 465 / 292 | 665 / 676 | 398 / 156 | 57 / 17 |
| 256 | 1,981 / 1,052 | 2,633 / 2,686 | 1,897 / 517 | 258 / 72 |
| 640 | 5,360 / 2,703 | 6,542 / 6,723 | 5,552 / 1,400 | 790 / 203 |
| 1,280 | 11,087 / 5,646 | 13,028 / 13,501 | 11,826 / 3,073 | 1,621 / 401 |

Across 2,560 trials there were 12,800 interior cuts and 15,360 hidden
spans, including 2,070 successes. A retained span has both original
endpoints and the original call count. Infer recovered 86.62% of
original cuts at 85.10% precision. Blind recovered 44.11% at 41.82%.

## What transferred

Each cell gives correct cue effects out of six on seed 0 / seed 1.
The last two rows are archived C42 controls with the count supplied.

| Grouping | 64 | 256 | 640 | 1,280 | Longer answers / 4,608 |
|---|---:|---:|---:|---:|---:|
| Infer | 2 / 3 | 6 / 6 | 6 / 5 | 6 / 6 | 4,608 |
| Blind | 0 / 1 | 0 / 1 | 0 / 2 | 1 / 3 | 1,536 |
| Individual moves | 1 / 4 | 4 / 4 | 3 / 4 | 4 / 3 | 2,688 |
| C42 Learned | 6 / 6 | 6 / 6 | 6 / 6 | 6 / 6 | 4,608 |
| C42 Uniform | 0 / 2 | 4 / 3 | 6 / 6 | 6 / 6 | 4,608 |

The planned early lead at 256, full recovery and final lead all passed.
Requiring the original number of calls as well as the effect gives
4, 10, 11 and 12 cases for Infer versus 0, 0, 1 and 2 for Blind.
Infer chose a single call twice across checkpoints and never at the
end. Blind did so eight times, five at the end. Infer had no tied
winning correlations. Blind had two. The parser itself had a tied
count only on the first trial of each stream for Infer, and always for
Blind. Tied best splits within the selected count occurred 26 / 87
times for Infer and 909 / 904 times for Blind on seeds 0 / 1.

**One apparent success was unstable.** For seed 1, cue 0 the intended
three-call half turn was represented by an eight-call winner at 256.
At 640 a reflection scored 0.220 versus 0.218 for the half turn.
By 1,280 the three-call half turn won. Equal tile effects can arise
from different strings. A winning string represents its pooled class.

We froze the final winner g, called it before the reader C and inside
guC and wgC with two earlier operations. Each cue reuses 192 test
tiles per seed. The 4,608 longer answers represent **384 layouts, three
effects and two seeds**. Each correct cue supplies 384 related answers.

| Probe | Infer | Blind | Total |
|---|---:|---:|---:|
| Isolated answers | 2,304 | 768 | 2,304 |
| Longer answers on seed 0 | 2,304 | 384 | 2,304 |
| Longer answers on seed 1 | 2,304 | 1,152 | 2,304 |
| Half turns in longer contexts | 1,536 | 768 | 1,536 |
| Intermediate boards | 6,912 | 2,304 | 6,912 |
| Intended answers after donor swaps | 6,912 | 2,304 | 6,912 |

## Why incomplete splits could still help

Two retrospective checks help explain the seed difference. Neither
supplied labels to the learner.

First, the two true pairs stayed above all competing pairs from update
74 on seed 0 but only from 571 on seed 1. The two true triples held
the top two positions from updates 1 and 6 respectively. The competing
pair `AA` still had 21.19% / 29.46% of the final probability among pairs.
It starts both original triples. As trial 642 illustrates, the model
can move a cut by reading `AAA AB` as `AA AAB`. On 796 of 958 incorrect
splits, `AA` was the only spelling outside the original four, including
176/230 errors on seed 0 and 620/728 on seed 1. This association leaves
open what caused the two streams to diverge.

Second, we used [C40's decomposition](../dev/boundary_credit.py)
on each final winning class. Each trial contributes its centered count
times its centered success bit divided by the full correlation denominator.
The columns below add to the mean winning correlation up to rounding.

| Seed | Exact split | Wrong split, hidden span retained | Other | Total |
|---|---:|---:|---:|---:|
| 0 | 0.4147 | 0.0276 | −0.0154 | 0.4268 |
| 1 | 0.2091 | 0.1503 | −0.0270 | 0.3324 |

On seed 1, even the incorrect splits supplied substantial evidence when
they preserved the relevant span. This decomposition cannot predict what
would happen if those trials were removed during learning.

## Cost and verification

Both arms evaluated the same graph for every feasible count. They used
63,570 / 62,592 legal edges per pass on seeds 0 / 1 for the maximum,
forward and backward passes. The scorer padded each trial up to the
largest legal count with identity maps. It excluded those dummy windows
from the scores. The number of real windows can vary with the chosen
count. Storage, tie handling and runtime can also differ.

| Per seed, 0 / 1 | Infer | Blind |
|---|---:|---:|
| Real windows | 27,409 / 28,113 | 29,828 / 29,818 |
| Compositions including padding | 38,624 / 38,228 | 38,624 / 38,228 |
| Correlation row updates | 445,920 / 443,424 | 445,920 / 443,424 |
| Observed score classes | 55 / 60 | 68 / 67 |

Run `make test verify` here with the archive, or `make run verify OUT=/tmp/c43-fresh`
with a fresh output directory and C42's original files under
`~/data/research/column/exp_00042/001_learned/`. CPU Python 3.12.3,
NumPy 2.4.2. Seventeen focused tests passed. C42 reproduced byte for
byte after generalizing the shared code. A second C43 run also matched
both JSON files, viewer and checksums exactly. The [audit](../dev/verify_unknown_count.py)
enumerated every possible split using rational arithmetic, reproducing
all 5,120 decisions, probabilities, ties, checkpoint weights, success
bits, 384 rankings and frozen tests. Chromium checked the posterior
display and 576 settings at each of three widths. The closed exam stayed sealed.

## Next proposal

A constant guess of six would have perfect count accuracy in this archive.
To test content-based counting, vary the true count among five, six and
seven with equal frequency **within each raw length** of 14 and 15.
Keep the parser unchanged. Report performance by count and by length,
separating cases where knowing the count forces the cut positions.
A length-only rule should be at chance on count. Include a supplied-count
control to check that the downstream task is still learnable.
