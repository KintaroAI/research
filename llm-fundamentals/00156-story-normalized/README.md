# F156 · Stable training exposes a quality gap at 2,048 bytes

**Negative · 29 December 2026** · [Plan](../tasks/00144-story-normalized.md) · [Training, samples and controls](/home/user/data/research/llm-fundamentals/exp_00156/001_stories/comparison.html) · [Independent scores](/home/user/data/research/llm-fundamentals/exp_00156/001_stories/verified.json)

**Normalizing each query and key sustained learning in all four
primary fits. Dense won on both quality and speed.** The grouped
reader finished 0.074 and 0.088 bits/byte behind Dense. The allowed
gap was 0.05 on each start. The six-minute gaps also exceeded it.
Cross took about 11% more training time despite having 49% fewer
parameters. Both readers often lost track of the actors in a story.

**The best losses came from Tree, which has full channel mixing
and pooled older blocks.** It reached 0.69063 and 0.69217 versus
0.70454 and 0.69931 for Dense. Tree retains T log T attention at
fixed width. This is the more promising configuration to test on
longer stories. The leading result came from a control. Its small
advantage deserves replication.

## What changed

Return to [F149](../00149-story-rate/README.md) and change only the
attention scaling. Normalize each 64-component query and key to
unit RMS before pooling, with epsilon 10⁻⁶ in FP32. Leave values,
empty slots, the dot-product divisor of eight and masks intact.
Apply the same operation in training, scoring and generation.
The [normalized loader](../dev/story_normalized.py) is essential.
The checkpoint shapes are identical to the earlier plain readers.
On the first start both plain readers had collapsed by 70k.
The normalized readers improved through 100k. This comparison
used an open development set across several attempts.

Every model uses four layers of width 256, a tied byte embedding
and sinusoidal positions. All train from scratch with the same
8 × 2,048-byte batches on the 4090. The same 1,638,400,000 targets
appear in the same order within start. Peak learning rate 0.0003
after 1,000 steps, constant through 70k, cosine to 0.00003. Use
F149's AdamW, BF16 Flash attention, CUDA graph and open splits.

| Reader | Attention | Channel projections | Parameters |
|---|---|---|---:|
| Dense | Full causal | Full | 3,215,872 |
| Tree | Local and pooled | Full | 3,215,872 |
| Exact | Full causal | Grouped | 1,643,008 |
| Cross | Local and pooled | Grouped | 1,643,008 |

Grouped projections split the channels in two and exchange groups
between layers. Pooling lets a query read its causal part of the
current 128-byte block, the preceding block and averages of earlier
keys and values over exponentially growing ranges. Work scales as
T log T at fixed width for Tree and Cross. Fewer projections and
a shorter list of keys can still cost wall time due to grouping,
packing and averaging.

## Same 100k updates

Loss in bits per byte on 8,388,608 held targets. Lower is better.
Accuracy measures the most probable next byte. Block start is loss
on the first 16 positions of each block. Erasure cost is loss with
remote summaries zeroed minus intact loss. Speed is throughput
relative to Dense on this start. Time includes staging from device
memory, model work, optimizer and synchronization every 100 updates.
It excludes evaluation, I/O and graph capture. Peak allocation
includes the training stream.

| Reader | Loss | Accuracy | Block start | Seconds | Speed | Peak MiB | Erasure cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense-1461 | 0.70454 | 84.33% | 0.74733 | 1,093.9 | 1.000× | 2,477 | — |
| Cross-1461 | 0.77850 | 82.80% | 0.83443 | 1,210.5 | 0.904× | 2,597 | +0.00011 |
| Exact-1461 | 0.79743 | 82.37% | 0.83985 | 1,212.4 | 0.902× | 2,450 | — |
| Tree-1461 | 0.69063 | 84.64% | 0.74847 | 1,089.5 | 1.004× | 2,640 | +0.00008 |
| Dense-1462 | 0.69931 | 84.45% | 0.74235 | 1,094.4 | 1.000× | 2,534 | — |
| Cross-1462 | 0.78703 | 82.64% | 0.84408 | 1,211.2 | 0.904× | 2,613 | +0.00011 |
| Exact-1462 | 0.79464 | 82.45% | 0.83673 | 1,214.0 | 0.902× | 2,474 | — |
| Tree-1462 | 0.69217 | 84.63% | 0.74865 | 1,091.0 | 1.003× | 2,656 | +0.00579 |

Restoring full attention alone in Exact left both grouped readers
behind. Replacing full projections with the two channel groups
cost 0.093–0.095 bits/byte with full attention and 0.088–0.095
with pooled attention. Grouping changes both connectivity and the
number of weights, so the comparison cannot separate those causes.
Tree was within half a percent of Dense in training time. Peak allocation
was 4.8–6.6% higher for Tree than Dense. The smaller parameter
count of Cross also did not translate into lower peak allocation.

Tree and Cross both improved mean loss relative to their
full-attention counterparts, but the effect was less favorable at
the first 16 bytes of a block. Tree lost 0.00008 and 0.00579 bits
per byte under erasure. Both Cross fits lost just 0.00011. These
do not meet the planned requirement for useful older summaries.
The distinction matters. Restricting attention can help optimization
even when the model barely uses the compressed history.

## Six minutes on the same device

Use the last jointly eligible minute through six. Each recorded
time can exceed its nominal target by at most two seconds.
All these observations precede the learning rate decay.

| Reader | Clock | Updates | Seconds | Loss | Block start | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Dense-1461 | clock | 33,000 | 360.72 | 0.83412 | 0.87720 | 81.60% |
| Cross-1461 | clock | 29,800 | 360.53 | 0.95054 | 1.00365 | 79.17% |
| Tree-1461 | clock | 33,100 | 360.58 | 0.81190 | 0.87222 | 82.09% |
| Exact-1461 | clock | 29,700 | 360.05 | 0.96546 | 1.00562 | 78.83% |
| Dense-1462 | clock | 32,900 | 360.06 | 0.83109 | 0.87370 | 81.67% |
| Cross-1462 | clock | 29,800 | 360.93 | 0.95509 | 1.00950 | 79.10% |
| Tree-1462 | clock | 33,000 | 360.18 | 0.81483 | 0.87664 | 82.04% |
| Exact-1462 | clock | 29,700 | 360.55 | 0.96297 | 1.00386 | 78.89% |

## Time to first observed validation score

Seconds until the first validation check at or below each threshold.
The 1.5 milestone was planned. The other thresholds describe the
recorded trajectory after observing the first pair. We checked
500, 1,200, 3,000 and 6,000 then every 10,000 updates. No interpolation
between checks. A dash means never observed.

| Reader | ≤1.5 | ≤1.0 | ≤0.9 | ≤0.8 |
|---|---:|---:|---:|---:|
| Dense-1461 | 65.5 | 218.6 | 218.6 | 546.7 |
| Cross-1461 | 72.6 | 362.9 | 605.1 | 1,089.4 |
| Exact-1461 | 72.7 | 363.7 | 727.4 | 1,212.4 |
| Tree-1461 | 32.7 | 108.9 | 217.9 | 435.8 |
| Dense-1462 | 65.7 | 218.9 | 218.9 | 547.2 |
| Cross-1462 | 72.7 | 363.4 | 605.6 | 1,211.2 |
| Exact-1462 | 72.8 | 364.2 | 728.4 | 1,214.0 |
| Tree-1462 | 32.7 | 109.1 | 218.3 | 436.6 |

## How much does each change cost?

Matched differences on contiguous blocks of 65,536 held bytes.
Resample 128 blocks in pairs, 2,000 times with seed 146. Positive
gaps mean the first named reader is worse. Intervals describe the
held split conditional on fixed weights. The two starts are shown
separately. Only Cross versus Dense had a registered margin.

| Start | Difference | Budget | Gap | 95% interval |
|---|---:|---:|---:|---:|
| 1461 | Cross minus Dense | final | +0.07396 | [+0.07323, +0.07464] |
| 1461 | Cross minus Dense | clock | +0.11642 | [+0.11563, +0.11719] |
| 1461 | Exact minus Dense | final | +0.09289 | [+0.09231, +0.09350] |
| 1461 | Tree minus Dense | final | -0.01391 | [-0.01444, -0.01338] |
| 1461 | Cross minus Tree | final | +0.08786 | [+0.08728, +0.08845] |
| 1461 | Cross minus Exact | final | -0.01893 | [-0.01955, -0.01833] |
| 1462 | Cross minus Dense | final | +0.08772 | [+0.08706, +0.08840] |
| 1462 | Cross minus Dense | clock | +0.12401 | [+0.12316, +0.12481] |
| 1462 | Exact minus Dense | final | +0.09533 | [+0.09476, +0.09588] |
| 1462 | Tree minus Dense | final | -0.00713 | [-0.00769, -0.00658] |
| 1462 | Cross minus Tree | final | +0.09485 | [+0.09433, +0.09540] |
| 1462 | Cross minus Exact | final | -0.00761 | [-0.00823, -0.00700] |

## Do the generated stories hold together?

One fresh model reviewer read every pair with reader, start and
length condition hidden. The rubric and order generator were
[saved before sampling](../dev/STORY_REVIEW.md). Each row counts
eight original prompts (0.8 temperature, up to 720 new bytes,
stopping at two line feeds). No rerolls. Individual ratings are
descriptive. They can change with the judge or prompt set.

| Reader | Addressed prompt | Fluent | Consistent | Stalling loop | Reached delimiter |
|---|---:|---:|---:|---:|---:|
| Dense 1461 | 4 | 1 | 0 | 2 | 8 |
| Cross 1461 | 6 | 2 | 0 | 1 | 4 |
| Dense 1462 | 6 | 3 | 1 | 1 | 8 |
| Cross 1462 | 4 | 1 | 1 | 1 | 6 |

**Both frequently dropped characters.** On the missing ball prompt
all four began by looking under a tree. Both Dense versions switched
from Mia to Lily. One Cross version repeated the loss and introduced
Anna and Ben. In the other, Sara took over. In the better Dense
box example, Kitty opens a box and finds a doll, though the last
sentence breaks down. The other Dense box example turns the word
cape into a verb and doubles Mom into two characters. Cross 1462
produced a short readable response about Ben and Lily going home
but skipped the rain. Neither reader followed the apples through
Tom's gift to his sister in either draw.

No continuation repeated an exact span of eight words. This check
misses semantic loops and repeated shorter phrases. The reader with
better held loss also reached the delimiter more often. The small
review does not establish a reliable difference in overall coherence.

[All notes before identification](/home/user/data/research/llm-fundamentals/exp_00156/001_stories/review/ratings.json) · [Masked pairs](/home/user/data/research/llm-fundamentals/exp_00156/001_stories/review/blind.json) · [Key and totals](/home/user/data/research/llm-fundamentals/exp_00156/001_stories/review/summary.json)

## Checks and reproduction

All 19 admission checks passed. The largest FP64 error on explicit
attention or cached logits was below 6 × 10⁻¹⁵ in setup. The BF16
score bound was below 8.04 on the test batch. All original
initializations and rates matched. Changing future bytes left earlier
logits unchanged. The [auditor](../dev/check_story_depth.py) rebuilt
the corpus, verified training order and recomputed losses from the
saved weights. All eight fits passed the stability check. On one final checkpoint
per architecture the largest explicit FP64 logit error was below
1.3 × 10⁻¹³. None of 512 sampled queries per layer placed over
99.9% of its weight on one position in any of 28 primary snapshots
([counts and entropy](/home/user/data/research/llm-fundamentals/exp_00156/001_stories/layers.json)).
Replaying the CPU sampling job gave a byte-identical file and every
continuation matched a second parallel decode.

We ran Dense and Cross then reversed order on the next start. At the
end of the primaries there were 5,998 seconds until the control cutoff.
Using 1,211.2 seconds plus 22 seconds overhead per fit and a 10%
reserve, four additional fits required 5,426 seconds. Six would have
required 8,139. This allowed both Exact and both Tree fits. Only 1,310 seconds remained when they finished. A Local pair needed
an estimated 2,719 seconds including the reserve. We stopped before
Local and Small. There is no matched retrained local-only control
or reduced-width comparison in this study.

With the archived F148, F149 and F151 results at the locations in
the [Makefile](Makefile) and the topic environment, run here with
fresh paths. Check admission before training. Keep the closed exam
sealed. The [report helper](../dev/story_budget.py) checks the paired
intervals from the raw rows. Use the [review instructions](../dev/STORY_REVIEW.md)
to inspect the saved samples. Subjective ratings can vary.

```sh
export OUT=/tmp/rebuild-f156/001_stories CACHE=/tmp/rebuild-f156/streams
export CUDA_VISIBLE_DEVICES=1
make -C ../dev test_all
make preflight
make run FITS="Dense-1461 Cross-1461 Cross-1462 Dense-1462"
make run FITS="Exact-1461 Exact-1462 Tree-1461 Tree-1462"
make sample verify attention page
../dev/venv/bin/python -B ../dev/story_budget.py "$OUT"
make -C ../dev test_all
```

## Decision

Keep normalized attention as the stability control. Prioritize Tree
for a long-context test. [F157](../00157-story-normalized-long/README.md)
tests the grouped design at 8,192. [F158](../00158-normalized-name/README.md)
changes a name in real story prefixes. [F159](../00159-normalized-cost/README.md)
checks the time spent on grouping and pooling separately.
