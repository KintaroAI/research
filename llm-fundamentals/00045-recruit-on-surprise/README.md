# F00045 · Can the learner recruit its own second model?

**Complete · One order missed · 2026-12-27** · [Plan](../tasks/00032-recruit-on-surprise.md) · [Implementation](../dev/recruit.py) · [Makefile](Makefile)

**The learner detected the change and formed two specialists in both directions.**
It saved an average after seven new excerpts in one order and three in the
other. Across eight return visits Winner saved 0.02875 and 0.04049 bits
per byte over keeping that average frozen. The first order narrowly missed
the required 0.03. Even allowing true source labels for update assignment
saved only 0.02943 in that order.

[Inspect every update](/home/user/data/research/llm-fundamentals/exp_00045/comparison.html) · [Scores and probes](/home/user/data/research/llm-fundamentals/exp_00045/summary.json)

## What could the model see?

Start from a single [F00033](../00033-matched-writing/README.md)
Transformer after 2,048 training batches on Shakespeare (S) or GPT-4
TinyStories (G). Use [F00040](../00040-short-returns/README.md)'s passages.
Predict 128 targets and take one update per excerpt. The first 256 excerpts
are familiar in style. Follow with 512 from the other source and eight
alternating return visits of 64 excerpts, starting with the familiar source.
No excerpt repeats in this trajectory. All are open development material.

Maintain a moving average with a 32-update half-life. Subtract predicted
entropy from log loss. The [F00036 alarm](../00036-average-on-alarm/README.md)
compares the last four adjusted errors with the previous 128. Trigger if
the recent mean exceeds that earlier mean by the larger of 0.1 or three
earlier standard deviations. Both uninterrupted controls stayed quiet on
all 1,024 updates. The first crossing was update 263 for SG and 259 for
GS. Both earned an autonomous split. No forced alternative ran.

Keep the average after the triggering update as a second predictor.
Live keeps its existing optimizer. Saved gets fresh AdamW moments with a
64-update warm-up. Both rates peak at 0.0001. Mix predictions starting at
equal weights from the very next excerpt. Adjust the mixture after each
character using earlier errors, with a 1/256 chance of switching per
character. No boundary resets. Allocate one update per completed excerpt.

* **Fixed** always updates Live. Both predict.
* **Labeled** updates Saved on the first source and Live on the second.
  Only this diagnostic sees a source label after scoring.
* **Winner** updates the branch with the smaller loss over the completed
  excerpt. Live wins ties.

## Predict before learning

Lower bits per byte are better. Columns exclude the common familiar prefix.
The first 512 include single-model observations through the alarm.

| Order | Update | First 512 | Eight returns | All 1,024 |
|---|---|---:|---:|---:|
| SG | Fixed | 2.23267 | 2.17114 | 2.20191 |
| SG | Labeled | 2.23267 | 2.14171 | 2.18719 |
| SG | Winner | 2.23543 | 2.14239 | 2.18891 |
| GS | Fixed | 2.55528 | 2.05521 | 2.30525 |
| GS | Labeled | 2.55528 | 2.01308 | 2.28418 |
| GS | Winner | 2.57001 | 2.01472 | 2.29237 |

In Fixed, the Live branch alone gives a single-model reference because
Saved never affects its updates. Its return scores were 2.21762 and
2.11269. Winner improved over those scores by 0.07523 and 0.09797. These
comparisons have different storage and inference costs. Fixed is the
prespecified comparator.

## Do the skills survive?

Score the system at each checkpoint on the original F00033 test and later
F00040 test for each source. Before is Live just before the change. Counts
start at the first novel update. Each test starts with neutral mixture weights.

| Order | Winner update | Familiar original | Familiar later | New original | New later |
|---|---|---:|---:|---:|---:|
| SG | Before | 2.49008 | 2.43492 | 2.58665 | 2.59300 |
| SG | 8 | 2.47939 | 2.42366 | 2.53715 | 2.54456 |
| SG | 128 | 2.47553 | 2.42269 | 2.27941 | 2.26406 |
| SG | 512 | 2.47583 | 2.42223 | 2.14118 | 2.10824 |
| SG | 1024 | 2.49169 | 2.44108 | 2.09438 | 2.05929 |
| GS | Before | 1.70545 | 1.61901 | 3.21794 | 3.19178 |
| GS | 8 | 1.69167 | 1.60851 | 3.19140 | 3.16288 |
| GS | 128 | 1.69147 | 1.60989 | 2.79607 | 2.77868 |
| GS | 512 | 1.68996 | 1.60956 | 2.66290 | 2.63790 |
| GS | 1024 | 1.69938 | 1.61890 | 2.64160 | 2.60458 |

All methods improved on both new probes by over 0.10 by update 512. Winner's
worst familiar loss at either decision point was 0.00616. Its largest new
loss against Labeled was 0.00371. Both are below the 0.03 limits.

On the original familiar test at the end, Live alone scored 2.72638 in SG
and 2.05301 in GS. Saved scored 2.49833 and 1.70046. On the new original
test, Live scored 2.09270 and 2.63844, ahead of Saved at 2.60040 and
3.19204. Part of the system still forgot the old skill. The other part
made it accessible.

## Who learned?

| Order | Saved on novel block after split | Saved on familiar returns | Saved on novel returns | Changes of winner |
|---|---:|---:|---:|---:|
| SG | 7 / 505 | 256 / 256 | 2 / 256 | 26 |
| GS | 11 / 509 | 250 / 256 | 1 / 256 | 29 |

Both branches predict on every post-split excerpt. Two optimizers run on
their own clocks. This experiment allows one split and uses texts of very
different styles. It leaves open whether the average survives a much
longer absence, how to decide on a third branch and how much the result
depends on the initial weights.

## Reproduction

Run `make test run verify page OUT=/tmp/recruit45` with the F00033 archive.
All 23 tests passed. The rerun checks the pretrained model hashes, optimizer
clocks, independent threshold crossings, every recorded cost and assignment,
states and report. Fixed and Labeled must match exactly through the novel
block, including both models at update 512.
