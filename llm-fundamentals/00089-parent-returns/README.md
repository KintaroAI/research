# F00089 · Does the protected parent need to learn again?

**Complete · Two of three primary starts passed · 2026-12-27** · [Plan](../tasks/00076-parent-returns.md) · [Code](../dev/parent_returns.py) · [Makefile](Makefile)

**Letting the parent learn beat skipping its wins by 0.01077–0.01393
bits per character when its skill returned.** Skipping saved just under
half the updates. Forcing the runner-up to learn instead damaged an
absent skill by over 0.25 twice. The strict goal of saving at least
0.01 over both alternatives in all three cases failed once.

[Explore all visits](/home/user/data/research/llm-fundamentals/exp_00089/comparison.html) · [All measurements](/home/user/data/research/llm-fundamentals/exp_00089/summary.json)

## The question after the third learner appeared

At 512 in [F00082](../00082-copy-window/README.md) and
[F00085](../00085-second-window/README.md), the system's predictions
benefited from preserving the original model while its copy learned.
Had the original been frozen after the split, the training choices
so far would have been identical. Now bring ordinary stories back.

Rebuild the same three-learner state just after 512 X excerpts. Each
contains 128 targets. S means Shakespeare, G is ordinary GPT-4
TinyStories and X is GPT-3.5 TinyStories with a and e exchanged.
SG and GS give the original training order. The copy was created
from whichever parent predicted four recent excerpts best when
the warning fired. The parent knew G in three starts. In the fourth
(2841 SG), it knew S.

Give each group 16 visits alternating 64 fresh G and 64 fresh X
excerpts, starting with G. There is no more S training. The earlier
work left too little fresh S to match these visits. This tests whether
other learning harms it. X is the next unused portion of the original
permutation. G comes from a new part of the training shard. No training
excerpt repeats along any path. The new G passage shared no matching
128-character window with the previous data or open tests.

The deployed mixture starts the returns with **98.75–99.60%** of
the vote on the copy. Carry the actual posterior from the preceding
training, including across every return. Each excerpt begins with
its own context character. No switch indicator, source labels or
visit length go to the models. All three predict. The original
probability of switching is still 1/256 per target. Open tests always
start with even votes.

## When the parent wins

Live lets the parent learn. Redirect freezes it and trains the best
of the other two instead. Skip freezes it and spends no update.
Other winners always train. Every update uses the same learning
rate of 0.0001. The original tie order prioritizes the copy.

The first three scores measure the forecasts before the corresponding
updates. Lower is better. Worst test cost is the largest increase from
the 512 checkpoint on any of five tests. Negative means all improved.

| Start | Policy | G | X | Combined | Steps | Worst test cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2701 SG | Live | 2.01090 | 2.10847 | 2.05968 | 1,024 | +0.00377 |
| 2701 SG | Redirect | 2.03611 | 2.23759 | 2.13685 | 1,024 | +0.00156 |
| 2701 SG | Skip | 2.03875 | 2.10848 | 2.07361 | 514 | +0.00352 |
| 2701 GS | Live | 1.99472 | 2.05563 | 2.02518 | 1,024 | -0.00315 |
| 2701 GS | Redirect | 2.00792 | 2.07652 | 2.04222 | 1,024 | +0.25513 |
| 2701 GS | Skip | 2.01648 | 2.05559 | 2.03604 | 525 | -0.00017 |
| 2841 SG | Live | 1.95183 | 2.30959 | 2.13071 | 1,024 | +0.00769 |
| 2841 SG | Redirect | 1.95173 | 2.30959 | 2.13066 | 1,024 | +0.00790 |
| 2841 SG | Skip | 1.95184 | 2.30959 | 2.13072 | 1,022 | +0.00768 |
| 2841 GS | Live | 1.98017 | 1.97408 | 1.97713 | 1,024 | +0.00054 |
| 2841 GS | Redirect | 1.99214 | 1.97483 | 1.98348 | 1,024 | +0.27489 |
| 2841 GS | Skip | 2.00172 | 1.97406 | 1.98789 | 523 | +0.00049 |

## What the assignments explain

- When the G parent returned, Live saved 0.02785, 0.02176 and
  0.02156 on G relative to Skip. The differences on X were all below
  0.00004 in magnitude. Skip avoided 510, 499 and 501 optimizer steps.
  Neither approach lost more than 0.004 on any earlier test.
- In 2701 SG, Redirect sent 1,003 updates to the copy. Its incoming
  X cost rose by 0.12912 versus Live. In the two GS cases the S learner
  took 446 and 511 updates. Its skill was absent throughout, yet the
  later Shakespeare tests cost 0.25513 and 0.27489 more at the end.
  The gain of Live against Redirect on returns in 2841 GS was only
  0.00636. That misses the 0.01 target despite the substantial harm
  Redirect caused on S. Scores on the current stream can conceal
  forgetting of an absent skill.
- In 2841 SG the copied parent was the S specialist. It won twice
  with Live and Skip. All three overall scores were within 0.00006.
  A frozen parent costs little in that case.

The choice here is whether to update an existing learner that already
predicts well. Skipping an update was safer for the other skills than
forcing another learner to take it in the two GS cases.

## Verification and limitations

Run `make test run verify page` with F00064, F00067, F00082 and
F00085. All 25 tests passed. Checked starting choices, forecasts,
parameters, clocks and probes against the archived runs. All 12
continuations reached 1,024. Frozen parent weights and optimizer
states were unchanged. The full repeat matched traces, scores,
weights and optimizer states. The viewer passed 192 visit selections.

Two starting seeds, one artificial spelling conflict, a shared new G
stream and four related starts. The X passages are unused on each
path here and were seen in previous longer experiments. These are
open comparisons. The update counts do not measure energy or runtime.
