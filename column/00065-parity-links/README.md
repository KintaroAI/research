# c/00065 · Can a rhythm reveal the inputs to XOR?

**Complete · 2026-12-28** · Source `c/00065` (`9e94e1ea`) · [Plan](../tasks/00056-parity-links.md) · [Model](../dev/parity_links.py) · [Reproduce](Makefile)

**Yes. Even the previous scene's activity revealed both inputs to XOR.**
With a persistent rhythm, grouping examples by current activity
(Adjusted) or previous activity (Lag) kept both originals on **16/16**
lists. Pooling the same examples (Raw) kept both on **3/16**.
After copies separated, the grouped methods made **63 live errors**
each versus **1,203** for Raw. On the final independent test they
made **0 versus 1,618**. Both comparisons cover 4,096 answers.

Removing the rhythm erased Lag's advantage. Adjusted still found ten
pairs. An input's partner can create a useful association just by
voting on which scenes count as highly active.

[Inspect live predictions](/home/user/data/research/column/exp_00065/001_parity/comparison.html) · [Scores](/home/user/data/research/column/exp_00065/001_parity/summary.json) · [Scenes and votes](/home/user/data/research/column/exp_00065/001_parity/evidence.json)

## What changed one answer?

Try **seed 6501, XOR with alternating rates, receiver 1**. It must
predict whether S7 and S23 differ. Raw ranked them fifth and twelfth.
Adjusted ranked them third and second. It kept both originals and
their copies S16 and S22. At scene 385 it still consulted S22.
Eight updates later it settled on the originals. At scene 401 S7
was on and S23 off. Adjusted answered one. Raw's table on S1 and S20
answered zero for every combination. This receiver made **2 versus 97**
live errors and **0 versus 125** final fair errors.

## Why separating scenes works

Within a phase the two original bits are independent with rate p.
Their XOR is one with probability 2p(1−p). The covariance of either
input with XOR is p(1−p)(1−2p). At rates 1/4 and 3/4 it flips from
+3/32 to −3/32. XOR itself has rate 3/8 in both phases. Pooling
equal phases therefore gives zero population covariance.

Each receiver ranks a sender by group size times absolute covariance
with its reported answer, summed across groups. Raw uses one group.
Adjusted uses a majority of the other 23 senders on the same scene.
Lag uses one shared bit from the previous scene, high if more than
12 of 24 senders were on. It starts low. Neither receives the phase.
Lag disagreed with it on 15 of 256 discovery scenes. The true phase
gave the predicted signs for all 32 operand positions across two seeds.

We used [C34](../00034-four-links/README.md)'s learner, timing and
layout generator with new seeds 6501 and 6502. Eight receivers target
adjacent originals on a ring. Every 16 scenes the rate switches.
Eight decoys follow more strongly at 1/32 and 31/32. Eight copies
match the originals through scene 384 and draw independently afterward.
Each receiver predicts before receiving a correctness bit. It reconstructs
the reported answer and updates the leader and a challenger. The
[existing ten rules](../dev/noisy_feedback.py) include XOR and AND.
All new trials use clean sensors and feedback.

After 128 scenes keep four senders and the existing votes of their
six pairs. Lower sender ID breaks ties. Keep learning for 256 more
scenes before separation and another 256 afterward. Freeze at 384 and
640 for fresh tests. The main test uses independent fair draws with
separate copies, shared across training conditions.

## Predictions with the rhythm

Adjusted and Lag selected identical lists, checks and votes, with no
ties at either cutoff. Each kept both originals and their copies on
every list. At 384 they made zero errors on aligned fair probes but
**1,944** if copies were already separate. Fifteen leaders used a
copy. All fifteen settled on the exact original XOR within **4–18**
updates of separation. Raw's 13 incomplete lists account for all
1,618 final errors. Five Raw lists had a tie at fourth place.

Errors across both seeds. Discovery covers 2,048 answers, practice
and live each 4,096, lifetime 10,240. Final fair covers 4,096 frozen
forecasts. The last column compares Adjusted with each method on
live answers where both had strict votes.

| Method | Pairs kept / 16 | Discovery | Practice | Live | Lifetime | Final fair | Both strict |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adjusted and Lag | 16 | 624 | 17 | 63 | 704 | 0 | 63 / 63 of 4,096 |
| Raw | 3 | 624 | 1,195 | 1,203 | 3,022 | 1,618 | 62 / 1,203 of 4,094 |
| Fixed | 1 | 624 | 1,413 | 1,380 | 3,417 | 1,849 | 63 / 1,379 of 4,094 |
| Shuffled | 0 | 624 | 1,628 | 1,564 | 3,816 | 1,970 | 63 / 1,563 of 4,091 |
| Open | 16 | 624 | 653 | 872 | 2,149 | 404 | 52 / 687 of 3,595 |
| Wide | 16 | 307 | 0 | 78 | 385 | 0 | 63 / 74 of 4,090 |

Strict means the consulted entry had a vote majority. Unseen or tied
entries predict zero. Both grouped methods beat Raw, random Fixed, receiver-permuted
Shuffled and unrestricted Open on all three planned error comparisons
in each seed. **Wide won over the lifetime** and tied on final fair.
It keeps all 276 pairs and checks 28 per receiver through 128, then
two. This costs 36,864 checks per run versus 10,240 for the others,
which also update 24,576 sender counts. [Training CPU seconds](/home/user/data/research/column/exp_00065/001_parity/cpu.json)
across both seeds were 0.76 Adjusted, 0.69 Lag, 0.69 Raw and 2.40 Wide,
including logging and excluding probes. The check budgets differ.

## Fair training exposes a second signal

Set every rate to 1/2 while retaining the initial copies. Counts below
are **pairs kept, live errors, final fair errors**. Each cell covers
eight lists and 2,048 answers per test.

| Training · seed | Adjusted | Lag | Raw | Wide |
|---|---:|---:|---:|---:|
| Rhythm · 6501 | 8, 26, 0 | 8, 26, 0 | 1, 683, 867 | 8, 30, 0 |
| Rhythm · 6502 | 8, 37, 0 | 8, 37, 0 | 2, 520, 751 | 8, 48, 0 |
| Fair · 6501 | 3, 626, 611 | 0, 1,029, 1,006 | 0, 1,004, 1,011 | 8, 27, 0 |
| Fair · 6502 | 7, 159, 124 | 0, 1,058, 1,016 | 0, 1,051, 1,011 | 8, 22, 0 |

Lag passed the planned external rhythm test. On fair training Adjusted
beat Raw on all three error comparisons but missed the required six
intact lists per seed. Wide solved both final tests. At two checks
Open also made fewer final errors than Adjusted, **359 versus 735**.
All 735 occurred on the six lists where Adjusted had lost an input.
Nine of the ten intact lists had a strict gap at fourth place.

Why could Adjusted still help? Even if A and its copy leave the vote,
the partner B votes twice. The high group favors B = 1, where XOR
reverses A. In the low group XOR tends to follow A. On fair draws,
excluding A and its copy makes A independent of B and the group.
Its conditional covariance with XOR then equals
(1−2P(B = 1 given group))/4.

A post-run [enumeration](../dev/check_parity_links.py) of all 65,536
equally likely fair scenes with aligned copies gives a population
score of **8.555** on the 128-scene scale both with and without
A's copy in the vote. Removing both operands and their copies gives
**zero**. Average measured scores across the 32 operand positions
were 8.799, 9.000 and 3.563 respectively. Absolute sample covariance
can be positive even under independence. The two exclusions and
true phase were evaluator diagnostics only.

## Controls and limits

- All four visible C34 cases on 3201 and 3202 reproduced exactly,
  including both feedback settings and 105 live errors per ranking.
  On the new paired clean AND cases Raw missed one pair, producing
  all 103 of its final errors. Both grouped methods made zero. They
  tied Raw on 6501, missing the strict advantage criterion.
- On hidden XOR a separate ring shared only the rhythm. Adjusted,
  Lag and Raw made 1,493, 1,532 and 1,491 live errors, and each made
  2,058 final fair errors. All 4,096 live answers per method were
  flagged by demotion or a tied entry. Substituting the historical
  majority would have saved 40 and lost 15 for Adjusted. On visible
  rhythmic XOR Adjusted and Lag had no flags. Every answer counted
  without substitution or refusal.

The two seeds share the same rhythm schedule. Receivers share senders.
The predictor gets a fixed wiring time and exactly four places.
**Next test proposed** · On fair draws make the copies independent
from the first scene. Does the partner's single vote still reveal
enough to beat pooling at the same cost?

## Reproduction and self-review

CPU, Python 3.12.3, standard library. [Plan](../tasks/00056-parity-links.md)
committed at `f3be5800`. From this directory run
`make run verify OUT=/tmp/c65-new` with a fresh path. BASE defaults
to the checksum-pinned C34 archive. The closed exam stayed sealed.

The first independent recount treated some decoys as copies.
Corrected at `e8f6232f`, it verified the original records unchanged.
The [final audit](/home/user/data/research/column/exp_00065/recheck.log)
at `29b38d71` added the exact enumeration. All 20 tests passed.
The [separate ballot reconstruction](../dev/check_learned_neighbors.py)
checked 1,138,688 calls, 409,600 training forecasts and 1,310,720
frozen forecasts. The four-worker run and [six-worker repeat](/home/user/data/research/column/exp_00065/compare.log)
matched byte for byte on evidence, summary and viewer.
[Offline Chromium](/home/user/data/research/column/exp_00065/browser.log)
checked 448 selections at each of three widths.

The [integration repeat](/home/user/data/research/column/exp_00065/merged.log)
used C64's version of the shared competition code and the final audit.
Its evidence, summary and viewer were byte-identical to the original run.
