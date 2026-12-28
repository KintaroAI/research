# F00111 · Can one copy learn the new material on its own?

**Complete · 28 December 2026** · Source `exp/00111` (`73c20849`) · [Plan](../tasks/00099-one-learner.md) · [Training](../dev/one_learner.py) · [Reproduce](Makefile)

**One learner did better on the new stories in both orders. The
system still missed the old-skill limit.** Choosing the busiest
copy after 64 passages and giving it the rest of the practice
improved final story loss by 0.05082 and 0.06862 bits per character
versus letting all four compete. Preserving the four originals kept
their weights intact. Letting the copy outvote them on a few old
passages cost 0.03896 and 0.03975 on the worst tests. The limit
was 0.03 on each.

[Inspect all six checkpoints](/home/user/data/research/llm-fundamentals/exp_00111/001_single/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00111/001_single/summary.json) · [Saved states and decisions](/home/user/data/research/llm-fundamentals/exp_00111/001_single/)

## A choice that helped 485 times and hurt 19 times

Choose Shakespeare first, Most, Table and 65,536 in the viewer.
On **new stories H** the copy won 485 of 512 prefixes. Every
win reduced loss on the continuation. On **Gio**, old stories
with i and o exchanged, the copy won 19 times. Every win raised
loss. In the other order it improved 494 of 512 H passages.
Every one of its 14 wins on the shorter Shakespeare end test hurt.
Allowing all four originals on every passage left the worst losses
unchanged. Test requiring stronger evidence before switching.

## One actual learner

[F109](../00109-long-absence/README.md) saw four of six old tests
deteriorate over 65,536 normalized GPT-3.5 TinyStories excerpts
(H). [F110](../00110-one-challenger/README.md) replayed the same
forecasts with access to the original four plus one challenger.
All four had continued learning. Here the challenger receives all
65,472 later updates, one per passage. Each arm sees each new
excerpt once. No training on old passages, no world labels and
no return during learning. The start of the absence was supplied.

Start with the four F107 Table predictors, seed 2701. SG learned
Shakespeare (S) before GPT-4 stories (G) in the earlier history,
GS reversed that order. Each source contributed two children.
Use the first 64 recorded F109 Table decisions including their
pre-update losses. Start from the selected child’s exact saved
weights, AdamW moments and clock at 64. Discard the other changes.

| Order | S0 | S1 | G0 | G1 | Most | Least |
|---|---:|---:|---:|---:|---|---|
| SG | 0 | 5 | 56 | 3 | G0 | S0 |
| GS | 0 | 11 | 1 | 52 | G1 | S0 |

Most had a large early advantage. By 1,024 its cumulative loss
beat Least by 0.36528 and 0.15754. By 65,536 it still led on H
with Add in SG by 0.03804, but trailed by 0.00568 in GS.
Selection also changes source history and optimizer state. This
does not isolate the effect of the number of early wins.

Each passage has one starting character, 32 prefix targets and
96 continuation targets. Give true previous characters for each
prediction. Score the continuation before updating on all 128
targets, with the same gradient clipping and effective learning
rate of 0.0001 as F109. No gradients reach the four originals.
The closed exam stayed sealed.

## How to read the comparisons

Use the same 3,072 open passages. S, Sio, G, Gio and H each have
512 examples. The io suffix exchanges i and o. End-S and End-G
have 256 examples each and come from the original F64 tests.

- **Original** uses the frozen four. **Current** uses F109’s
  four updated versions. Table 25 invites two, expanding to four
  on a close call. Free always invites four.
- **Add** always offers the new learner alongside the invited
  originals. **Replace** removes its original if invited, keeping
  the new learner eligible. **Alone** uses just that learner.
- **Retrospective** replaces the extra learner in Add with its
  F110 counterpart from the four-way competition.

Pick the smallest total loss over the prefix, breaking ties by
original index and favoring originals over the challenger.
[Evaluate](../dev/single_score.py) with learning off. Final Add with
Table must improve H by at least 0.03 over Original and stay within
0.03 of Current on H and the cumulative training stream. Each of
six old losses must stay within 0.03 of Original. Require both orders.

Most passed every check at 256, 1,024, 4,096 and 16,384 in both
orders. At the end Most and Least met every condition except old
skill retention in both orders. Replacing Most's original also
failed. Keeping Least's original was particularly valuable. On
Sio the extra loss fell from 0.55427 to 0.00495 in SG and from
0.64303 to 0.00190 in GS.

## Learning and access over time

Table access. Stream is the cumulative pre-update loss on H.
The next two columns compare it with F109 Table and show how
much H improved on the frozen test relative to Original. Positive
gain means improvement. Old is the largest of six increases for
Add. The last column requires every limit, including stream loss.

| Order and choice | Steps | Stream | vs F109 | H gain | Worst old | Test | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG Most | 64 | 2.05382 | +0.00000 | +0.03138 | +0.00887 | S | Yes |
| SG Most | 256 | 2.01017 | -0.04228 | +0.05441 | +0.00923 | Gio | Yes |
| SG Most | 1,024 | 2.01171 | -0.04830 | +0.08185 | +0.00834 | Gio | Yes |
| SG Most | 4,096 | 1.97006 | -0.05260 | +0.13658 | +0.00979 | end-S | Yes |
| SG Most | 16,384 | 1.88640 | -0.06391 | +0.28385 | +0.01180 | end-S | Yes |
| SG Most | 65,536 | 1.71175 | -0.07913 | +0.51431 | +0.03896 | Gio | No |
| SG Least | 64 | 2.05382 | +0.00000 | -0.00000 | +0.00274 | end-G | No |
| SG Least | 256 | 2.46345 | +0.41100 | -0.00489 | +0.00726 | Sio | No |
| SG Least | 1,024 | 2.37699 | +0.31699 | -0.01623 | +0.01071 | end-G | No |
| SG Least | 4,096 | 2.18801 | +0.16534 | +0.03301 | +0.02708 | end-G | No |
| SG Least | 16,384 | 1.99833 | +0.04802 | +0.21618 | +0.02095 | end-S | No |
| SG Least | 65,536 | 1.76713 | -0.02376 | +0.47627 | +0.03644 | end-S | No |
| GS Most | 64 | 2.02603 | +0.00000 | +0.02357 | +0.00439 | end-S | No |
| GS Most | 256 | 2.00109 | -0.02382 | +0.04189 | +0.00783 | S | Yes |
| GS Most | 1,024 | 2.00955 | -0.03962 | +0.07369 | +0.01413 | end-S | Yes |
| GS Most | 4,096 | 1.96867 | -0.03963 | +0.12930 | +0.00776 | S | Yes |
| GS Most | 16,384 | 1.87458 | -0.06732 | +0.32056 | +0.02485 | end-S | Yes |
| GS Most | 65,536 | 1.68606 | -0.08648 | +0.53590 | +0.03975 | end-S | No |
| GS Least | 64 | 2.02603 | +0.00000 | -0.00000 | +0.00238 | Gio | No |
| GS Least | 256 | 2.28403 | +0.25912 | -0.00816 | +0.00843 | end-S | No |
| GS Least | 1,024 | 2.16709 | +0.11792 | +0.03481 | +0.01317 | end-S | No |
| GS Least | 4,096 | 2.02889 | +0.02059 | +0.12222 | +0.00870 | end-S | Yes |
| GS Least | 16,384 | 1.87928 | -0.06263 | +0.33297 | +0.02687 | end-S | Yes |
| GS Least | 65,536 | 1.68239 | -0.09016 | +0.54158 | +0.03567 | end-S | No |

## How valuable is keeping the original?

Final Table access at 65,536. Each entry is the change from the
original four predictors on the same passages. Lower is better.
The table includes the choice of which one to keep at 64. Original
and Current have the same scores for either choice.

| SG | S | Sio | G | Gio | end-S | end-G | H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.00000 | +0.00000 | +0.00000 | +0.00000 | +0.00000 | +0.00000 | +0.00000 |
| Current | +0.24954 | +0.23594 | -0.21082 | +0.67592 | +0.24777 | -0.18211 | -0.46349 |
| Most Retrospective | +0.01716 | +0.00283 | -0.20772 | +0.03453 | +0.01954 | -0.17404 | -0.47078 |
| Most Alone | +0.70650 | +1.79826 | -0.30803 | +1.15674 | +0.70894 | -0.28816 | -0.54096 |
| Most Replace | +0.01493 | +0.00298 | -0.26652 | +0.03896 | +0.03693 | -0.26549 | -0.52377 |
| Most Add | +0.02218 | +0.00298 | -0.25443 | +0.03896 | +0.03263 | -0.23446 | -0.51431 |
| Least Retrospective | +0.00573 | +0.01076 | +0.00148 | +0.00808 | +0.00834 | +0.00235 | +0.00654 |
| Least Alone | +0.69758 | +1.58174 | -0.27204 | +0.93865 | +0.71389 | -0.24967 | -0.50721 |
| Least Replace | +0.00508 | +0.55427 | -0.22294 | +0.04894 | +0.03018 | -0.20564 | -0.47627 |
| Least Add | +0.01836 | +0.00495 | -0.22294 | +0.02833 | +0.03644 | -0.20564 | -0.47627 |

| GS | S | Sio | G | Gio | end-S | end-G | H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.00000 | +0.00000 | +0.00000 | +0.00000 | +0.00000 | +0.00000 | +0.00000 |
| Current | +0.33659 | +0.62309 | -0.20828 | +0.79824 | +0.32379 | -0.16213 | -0.46728 |
| Most Retrospective | +0.02055 | +0.00215 | -0.20101 | +0.02655 | +0.02457 | -0.15504 | -0.48172 |
| Most Alone | +0.82638 | +1.86112 | -0.30713 | +1.19429 | +0.81067 | -0.26801 | -0.55154 |
| Most Replace | +0.02182 | +0.00219 | -0.27186 | +0.02948 | +0.04227 | -0.22996 | -0.54320 |
| Most Add | +0.02408 | +0.00219 | -0.24970 | +0.03118 | +0.03975 | -0.22066 | -0.53590 |
| Least Retrospective | +0.00691 | +0.00593 | -0.00380 | +0.00118 | +0.00976 | -0.00168 | -0.03104 |
| Least Alone | +0.76200 | +1.67989 | -0.30669 | +1.06839 | +0.74996 | -0.27709 | -0.56164 |
| Least Replace | +0.00832 | +0.64303 | -0.25448 | +0.04660 | +0.02900 | -0.22956 | -0.54158 |
| Least Add | +0.01910 | +0.00190 | -0.25263 | +0.03539 | +0.03567 | -0.22956 | -0.54158 |

## Who answered?

Add, final tests. For H and the worst old test, count wins of
the new copy. Helpful and harmful count changes from the original
pool on those exact passages. Replacing an original by its own
descendant can change loss even when the family stays the same.

| Order and choice | Access | Test | Passages | Wins | Helpful | Harmful | Loss | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG Most | Table | Gio | 512 | 19 | 0 | 19 | 2.17337 | +0.03896 |
| SG Most | Table | H | 512 | 485 | 485 | 0 | 1.59167 | -0.51431 |
| SG Most | Free | Gio | 512 | 19 | 0 | 19 | 2.16214 | +0.03896 |
| SG Most | Free | H | 512 | 485 | 485 | 0 | 1.59155 | -0.50708 |
| SG Least | Table | end-S | 256 | 17 | 1 | 16 | 2.62806 | +0.03644 |
| SG Least | Table | H | 512 | 479 | 479 | 0 | 1.62971 | -0.47627 |
| SG Least | Free | end-S | 256 | 15 | 1 | 14 | 2.63119 | +0.03243 |
| SG Least | Free | H | 512 | 479 | 479 | 0 | 1.62971 | -0.46892 |
| GS Most | Table | end-S | 256 | 14 | 0 | 14 | 2.58959 | +0.03975 |
| GS Most | Table | H | 512 | 494 | 494 | 0 | 1.56661 | -0.53590 |
| GS Most | Free | end-S | 256 | 14 | 0 | 14 | 2.58749 | +0.03975 |
| GS Most | Free | H | 512 | 494 | 494 | 0 | 1.56661 | -0.53781 |
| GS Least | Table | end-S | 256 | 14 | 1 | 13 | 2.58552 | +0.03567 |
| GS Least | Table | H | 512 | 491 | 491 | 0 | 1.56093 | -0.54158 |
| GS Least | Free | Gio | 512 | 20 | 1 | 19 | 2.09394 | +0.03539 |
| GS Least | Free | H | 512 | 490 | 490 | 0 | 1.56316 | -0.54126 |

## Resources and limits

The first 64 excerpts require 166 prefix forecasts in SG and
174 in GS, with 32 targets each. Charge the full 128-target pass
to the training winner on every excerpt. Including the initial
period gives 8,393,920 and 8,394,176 forward targets for one arm.
F109 Table charged 13,632,064 and 13,760,384. Both make 65,536
updates. These counts do not measure runtime.

A deployment keeping four original predictors and up to four
temporary copies through 64 would store up to 17,989,632 bytes
of FP32 weights. Keeping one active copy afterward takes
11,243,520 weight bytes. One active set of Adam moments adds
4,497,408 bytes versus 17,989,632 for four. Counts exclude
optimizer clocks, activations, gradients and the shared Table
selector. This experiment reused F109 checkpoints to branch
both arms. The audit files store intermediate states too.

At evaluation, Add needs 10,650 and 10,668 prefix forecasts
per 3,072 tests with Table, including the challenger. Original
needs 7,578 and 7,596. Free Add would need 15,360. We computed
all candidates offline and replayed the stated rules.

The single source, one seed, fixed boundaries and spelling change
limit this conclusion. The two previous orders share the same
H passages. This tests next-character loss on actual histories.
It leaves open how to find a safe split during mixed practice,
detect a return and decide when an extra predictor can retire.

## Reproduction and checks

Use Python 3.12.3, NumPy 2.4.2 and PyTorch 2.10.0+cu128 with
the F109 and F110 archives. Use PCI order, SG on the RTX 3090
and GS on the RTX 4090. From this directory choose fresh paths.

```sh
export OUT=/tmp/f111-first REPEAT=/tmp/f111-repeat
make -j2 run
make score page verify
make -j2 run OUT="$REPEAT"
make score page verify OUT="$REPEAT"
make compare
```

- [Plan](../tasks/00099-one-learner.md) before the runs.
  The [first run](/home/user/data/research/llm-fundamentals/exp_00111/run.log)
  used `e4c03a4a`. A [CPU reference check](/home/user/data/research/llm-fundamentals/exp_00111/first-audit.log)
  flagged one target in an 896-value sample at 4,096 in GS Least.
  FP32 on CPU and GPU differed by 0.00008886 in natural log loss.
  [Rechecking in double precision](/home/user/data/research/llm-fundamentals/exp_00111/precision.log)
  passed the original thresholds. Revision `73c20849` changed the
  [checker](../dev/verify_single.py) alone. All 9,437,184 recorded
  single-learner probe losses matched exactly on the original GPUs.
- The [independent audit](/home/user/data/research/llm-fundamentals/exp_00111/full.log)
  matched F109, the first 64 decisions, optimizer clocks and
  weights, F110 controls, per-passage assignments and verdicts.
  [Browser tests](/home/user/data/research/llm-fundamentals/exp_00111/browser.log)
  checked all 336 selections at each of eight widths.
- A [second training run](/home/user/data/research/llm-fundamentals/exp_00111/repeat.log)
  from F109’s repeat matched every forecast array, decision,
  score and model fingerprint in both orders.
  [Comparison](/home/user/data/research/llm-fundamentals/exp_00111/compare.log)
  excludes timing and Git revision. The offline pages agree
  after removing elapsed times.
- [11 tests](/home/user/data/research/llm-fundamentals/exp_00111/tests-after.log)
  and the [CUDA suites](/home/user/data/research/llm-fundamentals/exp_00111/cuda-after.log)
  passed. [Source checksums](/home/user/data/research/llm-fundamentals/exp_00111/source.sha256)
  cover 80 files. The [214 archived results](/home/user/data/research/llm-fundamentals/exp_00111/results.sha256)
  matched the originals byte for byte.
