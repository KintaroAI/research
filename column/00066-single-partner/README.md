# c/00066 · Can one partner vote reveal XOR?

**Complete · 2026-12-28** · Source `c/00066` (`58915bb3`) · [Plan](../tasks/00057-single-partner.md) · [Model](../dev/single_partner.py) · [Reproduce](Makefile)

**One partner vote helped, but permanently closing the other links
cost more.** With all 24 inputs independent, ranking within high and
low activity (Adjusted) kept both XOR inputs on **10/32** lists.
Pooled ranking (Raw) kept both on **3/32**. Final errors fell from
**3,740 to 2,788** per 8,192 predictions. At the same two pair checks
per receiver per scene, keeping every pair eligible (Open) made
**528 errors**. Open stored 276 pairs instead of six after wiring.

All ten intact Adjusted lists settled on the exact original pair and
XOR within **6–20 updates** after wiring. The other 22 lists accounted
for every late live and final error. Keep unrestricted competition when
these pairs fit in memory.

[Inspect two forecasts](/home/user/data/research/column/exp_00066/001_partner/comparison.html) · [Scores](/home/user/data/research/column/exp_00066/001_partner/summary.json) · [Ballots and scenes](/home/user/data/research/column/exp_00066/001_partner/evidence.json)

## The fourth place

Try **6601, Adjusted** in the viewer. Receiver 1 needs S19 and S24.
They ranked first and fourth. S24 scored 5.44 against 4.72 for
the third strongest unrelated sender. The receiver settled on XOR
after 15 updates. On scene 385 it saw S19 on and S24 off and
correctly answered one.

Receiver 2 needs S24 and S1. Now S24 scored 4.44, just behind an
unrelated sender's 4.56. Fifth place locked it out. Receiver 2 made
135 late errors and 125 on the final test, each out of 256.

## Why the signal survives

In [C65](../00065-parity-links/README.md), eight copies repeated the
originals during discovery. Here **Independent** replaces those copies
with fresh fair bits from the start. The originals, targets, later
scenes and test draws match the original **Aligned** condition.
All 24 senders are independent in the primary comparison. Each of
eight receivers predicts whether two neighboring originals differ.
All feedback is clean. No learner sees the target rule, layout or roles.

Adjusted ranks A by the sum of group size times absolute covariance
with the reported answer. The group is a majority of the 23 other
senders. For target A XOR B, the partner B decides that majority when
the remaining 22 senders tie. This has probability
q = binom(22,11)/2²², about 16.8%. High activity favors B = 1, where
XOR reverses A. Low activity favors B = 0, where XOR follows A.
The conditional covariances are −q/4 and +q/4 respectively.

On 128 scenes the population score is therefore **32q = 5.382**.
An unrelated sender has zero population score. A useful scale check
is to use fixed fair means and subtract the high group's signed
contribution from the low group's. Each term is +1/4 on a pivotal
scene and otherwise ±1/4 with equal probability. The sum has standard
deviation 2.788. The actual ranking estimates group means and takes
absolute values, giving even unrelated inputs a positive sample score.

Mean operand scores over 32 positions per row. First, keep each
Independent scene fixed and change only B's weight in the vote.
Exclude B, use the actual vote, or replace B's former copy with B.
The first and third are evaluator diagnostics. Aligned changes all
eight copy positions through scene 384.

| Seeds | Exclude B | Single | Double B | Aligned | Third strongest unrelated in Independent |
|---|---:|---:|---:|---:|---:|
| 6501, 6502 | 3.365 | 5.500 | 9.505 | 8.799 | 5.326 |
| 6601, 6602 | 3.478 | 5.556 | 10.566 | 8.363 | 5.537 |

Both groups of seeds passed the planned checks for a weaker signal
with a single vote. Adjusted kept six pairs versus ten Aligned on
the earlier draws, four versus eight on the fresh draws. Across
Independent lists the weaker operand averaged only 4.159 against
5.431 for the third strongest unrelated sender. There were no ties
at fourth. Eighteen lists kept one original and four kept neither.

## Actual predictions

Before feedback the leader predicts from its four entries. A tie or
unseen entry predicts zero. Each receiver then recovers the reported
answer from correctness and updates the leader and one challenger.
At scene 128 restricted methods retain four senders and their six
pair histories. Lag groups by previous activity. Fixed draws random
links. Shuffled borrows another receiver's Adjusted list.

Independent errors over 4,096 discovery answers, 8,192 practice
answers (129–384) and 8,192 late live answers (385–640). Nothing
changes at 385 in Independent. Each fair column freezes the learner
at the stated scene and scores the same 8,192 fresh answers.

| Method | Intact / 32 | Discovery | Practice | Late | Lifetime | Fair 128 | Fair 256 | Fair 384 | Fair 640 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Adjusted | 10 | 1,858 | 2,848 | 2,845 | 7,551 | 4,019 | 2,780 | 2,769 | 2,788 |
| Lag | 1 | 1,858 | 3,941 | 3,989 | 9,788 | 3,895 | 3,997 | 3,960 | 3,982 |
| Raw | 3 | 1,858 | 3,762 | 3,782 | 9,402 | 3,884 | 3,704 | 3,776 | 3,740 |
| Fixed | 1 | 1,858 | 3,930 | 3,933 | 9,721 | 4,022 | 3,903 | 3,974 | 3,883 |
| Shuffled | 1 | 1,858 | 3,918 | 3,957 | 9,733 | 3,918 | 4,020 | 3,953 | 3,929 |
| Open | 32 | 1,858 | 2,869 | 1,579 | 6,306 | 3,324 | 2,841 | 2,146 | 528 |
| Wide | 32 | 1,050 | 0 | 0 | 1,050 | 0 | 0 | 0 | 0 |

Adjusted beat Raw, Lag, Fixed and Shuffled on **every seed** on
late live, common strict and final fair errors. Against Raw the
common strict count was 2,800 versus 3,739 errors on 8,097 answers.
Against Open it lost 2,595 versus 1,099 on 7,243. Adjusted passed
the weaker directional test in both seed groups. Its 2, 4, 2 and 2
intact lists all missed the required six per seed.

Open took a median 250.5 updates after wiring to settle among its
28 successful receivers. All standard methods make 10,240 pair
checks and update 24,576 sender counts per run. Wide skips sorting
and checks 28 pairs per receiver through 128, totaling 36,864.
[Training CPU seconds](/home/user/data/research/column/exp_00066/001_partner/cpu.json)
across four Independent runs were 1.37 Adjusted, 2.10 Open and
4.72 Wide, including logging and excluding probes.

**Hidden control.** With an inaccessible independent target ring,
Adjusted made 4,180 final errors, Raw 4,030 and Lag 4,001. All 8,192
late Adjusted answers were flagged by demotion or tied votes.
Substituting the historical majority would save 1,763 mistakes and
introduce 1,815. On visible Independent answers the corresponding
counts were 5,632 flags, 1,222 saved and 1,179 lost. No substitution
or refusal contributed to any score.

## Reproduction and limits

CPU, Python 3.12.3, standard library. Plan committed at `33e05384`.
Run `make run verify OUT=/tmp/c66-new` here with a fresh path.
BASE defaults to the pinned C65 archive. Both earlier Fair records
matched exactly. The closed exam stayed sealed.

Self-review with a [separate reconstruction](../dev/check_single_partner.py).
[All 25 tests](/home/user/data/research/column/exp_00066/tests-after.log)
and the [audit](/home/user/data/research/column/exp_00066/verify.log)
passed across 1,179,648 calls, 430,080 training and 1,032,192 frozen
forecasts, including the C65 controls. A [six-worker repeat](/home/user/data/research/column/exp_00066/compare.log)
matched the four-worker evidence, summary and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00066/browser.log)
checked 672 selections at each of three widths.

Receivers share inputs. Only two of the four layouts were fresh.
Aligned changes both the majority and the competing pairs. The
diagnostic scores isolate voting weight, without measuring how
training on those hypothetical scores would change predictions.

A further [integration repeat](/home/user/data/research/column/exp_00066/merged.log)
with C64's version of the shared competition code reproduced
the evidence, summary and viewer byte for byte.
