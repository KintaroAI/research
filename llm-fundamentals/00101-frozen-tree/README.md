# F00101 · Can a frozen specialist raise two more precise predictors?

**Complete · 27 December 2026** · Source `exp/00101` (`d56ef64f`) · [Plan](../tasks/00089-frozen-tree.md) · [Training](../dev/frozen_tree.py) · [Scoring](../dev/tree_score.py) · [Reproduce](Makefile)

**The children specialized. Giving the frozen parents exclusive control over access
hurt prediction.** Changing just the spelling of a passage switched the child in
91–93% of cases where both versions reached the intended parent. Each child beat
its sibling on new continuations. Four children competing directly predicted better
than the tree in both orders and kept the old skills within the retention limit.
Even exact copies specialized when only the winner learned. Stop at this generation.

[Explore the tree at six checkpoints](/home/user/data/research/llm-fundamentals/exp_00101/comparison.html) · [Scores, counts and decisions](/home/user/data/research/llm-fundamentals/exp_00101/summary.json)

## Which comparison decides growth?

Each number is the mean loss in bits per character across four equally weighted
conditions on unseen passages. Lower is better. SG learned Shakespeare then stories
before the split. GS started in the opposite order. The original models already
specialized by source. Their descendants could learn either ordinary spelling
or a spelling that exchanges **i** and **o**. We gave them no labels.

| After 4,096 updates | SG | GS |
|---|---:|---:|
| Frozen originals | 2.81604 | 2.79604 |
| Pair continuing to learn | 2.40917 | 2.37763 |
| Tree with shifted children | 2.39129 | 2.34128 |
| Tree with exact twins | 2.39328 | 2.34114 |
| **Flat competition from birth** | **2.37358** | **2.32920** |
| Diagnostic · Tree children competing freely at test | 2.37599 | 2.32726 |
| Diagnostic · Tree given the correct parent at test | 2.35030 | 2.30226 |

All three checks were required in each order. The first two ask whether the
children add useful capacity. The third asks whether to repeat this architecture.

| Planned test | SG | GS |
|---|---|---|
| Save ≥0.03 over Pair and Frozen, keep both old skills within 0.03 of Frozen | **Miss** · saved 0.01788 over Pair | **Pass** · saved 0.03635 |
| Both children earn their place under each parent | **Pass** | **Pass** |
| Save ≥0.03 over Flat | **Miss** · cost 0.01771 | **Miss** · cost 0.01208 |

Flat saved 0.03559 and 0.04843 over Pair. Both advantages over Tree are smaller
than the 0.03 practical threshold. A 95% paired bootstrap interval for Tree's excess
over Flat was 0.00890 to 0.02664 in SG and 0.00172 to 0.02237 in GS. This exploratory
check resamples 256 passages per source, keeping both spellings together, 4,000
times with seed 2924. It measures variation across passages for these fixed models.
It cannot measure variation between seeds.

## What the children inherit

[F64](../00064-local-split/README.md) already produced a Shakespeare specialist (S)
and a GPT-4 TinyStories specialist (G) from one initial learner. SG learned Shakespeare
first and GS learned stories first. We supplied the time of the next split, after all
32 F64 return visits. The parents were unchanged from that point in both tree variants.

Each child gets its own 562,176 weights, AdamW moments and step count. Within a sibling
pair, add and subtract the same Gaussian draw scaled to 0.1% of each tensor's RMS.
For Twins the copies start identical. Ties go to the first candidate. The first
winner gets an update, so even identical siblings can diverge. Neither child gets
a spelling assignment. All learning rates stay at 0.0001.

| System | Select using the first 32 targets | Models stored | Candidates scored | Updates per excerpt |
|---|---|---:|---:|---:|
| Frozen | Choose one original | 2 | 2 | 0 |
| Pair | Choose one original | 2 | 2 | 1 |
| Flat | Choose directly among the four shifted children | 4 | 4 | 1 |
| Tree | Choose a frozen parent, then choose one of its two shifted children | 6 | 4 | 1 |
| Twins | Use the same two levels with exact copies | 6 | 4 | 1 |

At each choice minimize cumulative prediction loss. One initial character and
32 observed targets supply the evidence. The selected model predicts the remaining
96 next characters with the actual preceding text. The route stays fixed until the
excerpt ends. Then update the winner on all 128 targets. No replay. Training always
starts a new context at the next excerpt. This supplies the excerpt boundaries.
Neither source nor spelling labels enter the competitions.

Count 2,248,704 bytes per model in FP32 plus two such moment arrays for each
trainable model, excluding clocks. A deployed Tree stores 13,492,224 weight bytes
and Flat stores 8,994,816. Both use four optimizer states during learning. For
verification the runner also keeps the original optimizer snapshots. It computes
full losses on the entire excerpt for all candidates and caches the unchanged
parent losses once for both trees. The test archive includes all six models per
tree to score alternative routes. These are logical costs. The two-level choice
is sequential and the four-way choice can run in parallel.

## Matched spelling test

Shuffle 1,024 fresh training excerpts per source and spelling together. No base
passage occurs twice in training. At evaluation, take 256 different new passages
per source and present **both** spellings of each. This gives 1,024 observations
from 512 underlying passages. Five pairs have identical opening context and 32
targets, so routing must match even though their suffixes differ. Recheck the two
unchanged 256-excerpt end probes from F64 separately, without updates. The original
open probes are development data. The closed exam stayed sealed.

The [data builder](../dev/tree_text.py) uses normalized lowercase letters and spaces.
For S, 626 candidate windows from [Project Gutenberg's complete Shakespeare](https://www.gutenberg.org/ebooks/100)
shared at least 48 consecutive characters with prior Shakespeare or already selected
windows and were excluded. G uses one window per distinct data03 record from rows
50,000 through 54,137. We checked 128-character matches across train and test and
against earlier S and G material. The archive records offsets and hashes. The shared stream
uses seed 2922 and the opposing shifts use 2923. Both orders reuse initialization
2701, one stream and the same probes. SG ran on the RTX 3090 and GS on the RTX 4090.
Compare methods within orders. These are two related cases with an artificial spelling
rule, and the test cannot establish semantic understanding or automatic growth.

## What did each child learn?

Tree route counts on new passages. Each row totals 256 per order. The letters identify
the original parent. The index identifies a child. For example, in SG the
story parent sent ordinary stories mostly to G0 and swapped stories to G1.
In GS the two roles reversed.

| Condition | SG S0 | SG S1 | SG G0 | SG G1 | GS S0 | GS S1 | GS G0 | GS G1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shakespeare | 18 | 213 | 23 | 2 | 17 | 227 | 0 | 12 |
| Shakespeare i↔o | 231 | 5 | 0 | 20 | 217 | 6 | 33 | 0 |
| Stories | 4 | 10 | 230 | 12 | 2 | 14 | 6 | 234 |
| Stories i↔o | 44 | 0 | 3 | 209 | 30 | 0 | 221 | 5 |

**Matched intervention.** If both spellings reached the intended parent, how often
did the spelling change switch children? The denominator stays fixed because the
parents are frozen. Of 512 pairs in each order, 434 and 439 qualified. With the
correct parent supplied on all 512, the final counts were 467 and 477.

| Updates | SG switches / 434 | GS switches / 439 | SG Tree | SG Pair | SG Flat | GS Tree | GS Pair | GS Flat |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 132 | 137 | 2.81590 | 2.81604 | 2.81590 | 2.79602 | 2.79604 | 2.79602 |
| 128 | 207 | 243 | 2.71511 | 2.68991 | 2.70915 | 2.66776 | 2.64060 | 2.66318 |
| 512 | 312 | 319 | 2.57100 | 2.56264 | 2.56611 | 2.52450 | 2.52221 | 2.51733 |
| 1,024 | 364 | 359 | 2.49733 | 2.50294 | 2.48538 | 2.45640 | 2.47012 | 2.44757 |
| 2,048 | 379 | 391 | 2.43947 | 2.45819 | 2.42375 | 2.39172 | 2.42292 | 2.38138 |
| 4,096 | 397 | 409 | 2.39129 | 2.40917 | 2.37358 | 2.34128 | 2.37763 | 2.32920 |

**Did choosing the child help?** On every new passage routed to a parent, including
source mistakes, compare each child against its sibling on the 96 targets after
selection. Gains are positive when the decision helped. Shuffle is the exact expected
cost of permuting assignments within the parent minus actual loss. Multiply each
child's mean across the parent's passages by its observed share and add the two.
Single always uses the better of the two on that test set, a generous control.

| Parent | Updates 0 / 1 | Test routes 0 / 1 | Child 0 gain | Child 1 gain | Gain vs shuffle | Gain vs single |
|---|---:|---:|---:|---:|---:|---:|
| SG S | 1,251 / 812 | 297 / 228 | 0.54322 | 0.17563 | 0.17661 | 0.07627 |
| SG G | 1,015 / 1,018 | 256 / 243 | 0.22753 | 0.60695 | 0.20848 | 0.11673 |
| GS S | 1,187 / 906 | 266 / 247 | 0.59776 | 0.20799 | 0.20116 | 0.10014 |
| GS G | 1,074 / 929 | 260 / 251 | 0.69708 | 0.43330 | 0.28251 | 0.21283 |

All four pairs passed the 10% minimum for each child's updates and routes, positive
individual gains and 0.03 joint gain over shuffled assignments. Exact twins also
passed all four sibling checks. Their final losses differed from Tree by +0.00199
and −0.00014. In SG, shifting the children helped by 0.02526 at 512 updates.
The same shift cost 0.00296 in GS at that point. There is no consistent benefit.

## Acquisition and retention

The final two columns are signed changes from the Frozen pair on the original
end probes. A positive number means a loss of accuracy. The retention limit is
+0.03 per source. The first four columns give absolute losses on new passages.

| Order and system | S | S i↔o | G | G i↔o | Old S change | Old G change |
|---|---:|---:|---:|---:|---:|---:|
| SG Frozen | 2.67646 | 3.47223 | 2.05851 | 3.05696 | 0 | 0 |
| SG Pair | 2.65114 | 2.69764 | 2.10431 | 2.18360 | +0.01563 | +0.08809 |
| SG Tree | 2.60944 | 2.71292 | 2.04009 | 2.20271 | −0.02691 | +0.01249 |
| SG Twins | 2.61106 | 2.71139 | 2.04592 | 2.20477 | −0.02471 | +0.02157 |
| SG Flat | 2.60026 | 2.70608 | 2.03065 | 2.15734 | −0.03107 | +0.01026 |
| GS Frozen | 2.63518 | 3.57034 | 2.03291 | 2.94572 | 0 | 0 |
| GS Pair | 2.59726 | 2.66613 | 2.10166 | 2.14546 | +0.00872 | +0.07157 |
| GS Tree | 2.56428 | 2.70310 | 2.01129 | 2.08646 | −0.02469 | −0.01139 |
| GS Twins | 2.56397 | 2.70350 | 2.01133 | 2.08577 | −0.02630 | −0.01123 |
| GS Flat | 2.55364 | 2.66788 | 2.02602 | 2.06926 | −0.04101 | −0.00724 |

Pair initially learned faster. At the end it still led Tree on both swapped sources
in SG and swapped Shakespeare in GS, while paying more on ordinary stories in
both orders. The mixed stream gives continuing practice on ordinary text. This
measures interference during practice. Long absences remain untested.

## Where the tree lost ground

The frozen parents chose the source correctly on 3,695 / 4,096 training excerpts
in SG and 3,709 in GS. On new tests they chose correctly on 921 and 933 of
1,024. Median gaps between the two parent prefix losses ranged from 0.370 to
0.677 bits per character across the eight order and spelling conditions.
Median gaps between eligible children ranged from 0.202 to 0.607.

Two evaluations keep every learned weight fixed and change only who may answer.

- **Free** removes the parent decision at test time. This saved 0.01530 and
  0.01402, bringing the Tree children within 0.0025 of Flat in both orders.
  They still trained behind the gate. Flat competed across all four during learning.
- **Supplied** uses the true source at test time. Among the 103 and 91 mistakes
  it improved 100 and 87 continuations, saving 0.04099 and 0.03902 overall.
  This diagnostic has information the system lacks. It does not repair missed
  training opportunities. Even these scores would beat Flat by less than 0.03.

**Exploratory check.** On passages where the parent picked the right source,
Tree beat Flat by 0.00571 and 0.01372. On those routed to the wrong source,
Tree cost 0.22712 and 0.27656 more than Flat. These groups depend on the parent
decision. The Free comparison above isolates the effect of removing it.

Sort new trials by the absolute difference in parent prefix
loss. The closest quarter of decisions held 83/103 and 69/91 source errors. This
quarter contributed 0.01278 and 0.01180 of Free's gains, dividing by all targets.
That suggests checking the other children on uncertain inputs. The quarter was
defined on the whole test set. A usable threshold must come from earlier data.

| Training order | System | Pre-update suffix loss | Winner changes / 4,095 | Updates in model order |
|---|---|---:|---:|---|
| SG | Pair | 2.47948 | 2,041 | 2,041 / 2,055 |
| SG | Tree | 2.47190 | 3,056 | 1,251 / 812 / 1,015 / 1,018 |
| SG | Twins | 2.48134 | 3,065 | 818 / 1,245 / 1,020 / 1,013 |
| SG | Flat | 2.45710 | 3,041 | 1,185 / 822 / 1,004 / 1,085 |
| GS | Pair | 2.44825 | 1,997 | 2,265 / 1,831 |
| GS | Tree | 2.42519 | 3,064 | 1,187 / 906 / 1,074 / 929 |
| GS | Twins | 2.42444 | 3,063 | 912 / 1,181 / 1,074 / 929 |
| GS | Flat | 2.41394 | 3,049 | 1,289 / 936 / 980 / 891 |

These transition counts include changes in source and spelling. Excerpts are
shuffled. They say little about switching within a continuous document.

## Reproduction and checks

Use the topic environment, both GPUs, the original F64 archive, data03 and data00.
The [Makefile](Makefile) checks the Gutenberg edition by digest. If its public URL
changes, supply the archived file. Use a new output folder for training.

```sh
export OUT=/tmp/f101-fresh
export BOOK="$HOME/data/research/llm-fundamentals/exp_00101/pg100.txt"
make test
make -j2 run
make score verify confirm page
```

The [plan](../tasks/00089-frozen-tree.md) was committed at `02e8a1bb`. We ran
`e77e16cb` with `BASE=/tmp/f96seed` after matching the F64 digests. The
[tests](../dev/test_frozen_tree.py) check causal prefixes, ties, opposing shifts,
a single updated optimizer, idle children and the exact permutation mean.
The [independent CPU audit](../dev/verify_tree.py) replayed decisions from raw
losses and checked classes, original probes, passage pairs, clocks, model and
optimizer hashes, scores, bootstrap intervals and gates.

One of 21,504 individual CPU spot checks exceeded the initial absolute tolerance
of 0.00005 nats. For SG Twins G1 on target 97 of ordinary story 38, the discrepancy
was 0.000199 nats on a loss of 14.9053. The CPU check now includes relative tolerance
0.00002 per target and requires exact sampled choices and mean prefix and suffix
differences below 0.000005 bits per character. The largest suffix difference was
0.00000306. [Recomputing on the original GPUs](../dev/check_tree_gpu.py) from the
28 saved final learners reproduced all 5,505,024 test losses exactly. The original
decision limits stayed fixed. The offline viewer passed 672 selections at each
of five browser widths from 320 to 1,280 pixels.

All six experiment tests and the topic CUDA suites passed. An exact repeat was
interrupted during Flat after completing Tree in both orders. We kept those two
completed trees and restarted each remaining independent arm from its original
F64 state with the same stream and training function. The second run matched
all input arrays, per-target losses, choices, checkpoint model and optimizer
digests, scores and [viewer](../dev/tree_page.py). This checks reproducibility
on the original hardware. It supplies no additional independent seed.

## Next

Keep Flat as the control. Test whether a **cheap** selector can let just two
children compete on clear inputs and all four on uncertain inputs. Full Transformer
parents already consume two of four forecasts. Use the training prefixes to set
the uncertainty cutoff, then freeze it before scoring new passages. Compare with
randomly spending the same number of extra forecasts. Check quality, access to
old skills and total computation before considering a third generation.
