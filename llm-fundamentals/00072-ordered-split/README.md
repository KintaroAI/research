# F00072 · Can the two learners form in document order?

**Complete · One order missed the retention target · 2026-12-27** · [Plan](../tasks/00059-ordered-split.md) · [Code](../dev/ordered_split.py) · [Makefile](Makefile)

**The two branches specialized, but one old score fell too far.**
After stories then Shakespeare, the later story passage cost 0.03395
bits per character more than before the change. The limit was 0.03.
Both directions improved on the single learner by over 0.07 on returns.
The result after the skill comes back can hide the earlier loss.

[Inspect every block and visit](/home/user/data/research/llm-fundamentals/exp_00072/comparison.html) · [Full scores](/home/user/data/research/llm-fundamentals/exp_00072/summary.json)

## A slower signal

Start with [F00064](../00064-local-split/README.md)'s random 562,176
parameter Transformer, seed 2701. This time both texts arrive in
document order, each in 6,144 excerpts of one context character and
128 targets. S is normalized Shakespeare and G is GPT-4 TinyStories.
A total of 32 alternating visits of 64 fresh excerpts follow as before.
The Transformer starts a fresh context on each excerpt. No replay and
no source labels. The text order and the detector both differ from
F00064, so compare controls **within** this run.

Use the [F00071](../00071-persistent-change/README.md) All rule. It
compares the last 64 excerpts of letter transitions with the earlier
ones. It calibrates for the first 1,024 excerpts. After 32 consecutive
crossings of the learned threshold it turns the running weight average
of Live into a second learner called Saved. Live trains at 0.001 up to
and including that step. Both then train at 0.0001. Live keeps its
optimizer. Saved warms up for its own first 64 updates. Both predict.
Earlier errors weight the votes. Fixed updates only Live. Single scores
that same Live alone. Winner updates the better predictor of the
completed excerpt.

| Order | Detection delay | Old test | Before | Live at split | Saved at split | Pair at split |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| SG | 83 | Original S | 2.79870 | 3.08988 | 2.84998 | 2.85522 |
| SG | 83 | Later S | 2.77116 | 3.05769 | 2.82206 | 2.82715 |
| GS | 75 | Original G | 2.24689 | 2.44612 | 2.26298 | 2.26806 |
| GS | 75 | Later G | 2.18660 | 2.42857 | 2.22244 | 2.22766 |

Lower costs are better. The average was better on every old test at
the split, but it already lagged behind the pre-switch model. With a
32-update half-life about 17% and 20% of the pre-change average remained
in the two averages, respectively. Individual later weight updates
can still contain old information.

## Before and after the return

Before is Live just before switching. The next five columns show the
end of the second source with the old skill still absent. The last
shows Winner after 32 visits. Tests never update weights.

| Order | Test | Before | Single | Fixed pair | Winner Live | Winner Saved | Winner pair | After visits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG | Original S | 2.79870 | 3.06454 | 2.84238 | 3.07185 | 2.82324 | 2.82072 | 2.65270 |
| SG | Original G | 2.82307 | 2.05688 | 2.05803 | 2.06916 | 2.42368 | 2.06357 | 2.03257 |
| SG | Later S | 2.77116 | 3.01898 | 2.81055 | 3.02573 | 2.78353 | 2.77982 | 2.61133 |
| SG | Later G | 2.83227 | 1.99562 | 1.99901 | 2.00395 | 2.44375 | 2.00557 | 1.96993 |
| GS | Original S | 3.22070 | 2.69289 | 2.69337 | 2.69406 | 2.96308 | 2.69365 | 2.64244 |
| GS | Original G | 2.24689 | 2.47233 | 2.25399 | 2.47305 | 2.26365 | 2.25636 | 2.08548 |
| GS | Later S | 3.20227 | 2.63284 | 2.63507 | 2.63364 | 2.93974 | 2.63537 | 2.59942 |
| GS | Later G | 2.18660 | 2.46895 | 2.21862 | 2.46985 | 2.22298 | 2.22055 | 2.01976 |

Before the first return, Saved received 574 of 6,061 second-source
updates in SG and 65 of 6,069 in GS. In SG its original Shakespeare
cost recovered from 2.84998 to 2.82324. In GS the later story cost
stayed near 2.223. The pair also missed the 0.03 limit on this
passage. Fixed's pair lost 0.03202 there. The issue was already
visible during the wait for confirmation.

| Returns | Single | Fixed pair | Winner pair | Saved on first | Live on second |
| --- | ---: | ---: | ---: | ---: | ---: |
| SG | 2.32164 | 2.31408 | 2.25032 | 1,022 / 1,024 | 1,014 / 1,024 |
| GS | 2.34454 | 2.33706 | 2.26306 | 994 / 1,024 | 1,023 / 1,024 |

Winner improved on Fixed by 0.06376 and 0.07400 during returns and
on Single by 0.07132 and 0.08147. After those visits the pair beat
the old baseline on all four old tests by at least 0.145. There is
a clear difference between remembering through an absence and
recovering during new training. A slower average before detection
is a direct check on the former.

## Scope and checks

Run `make test run verify page` with F00064 and F00071's archives.
All 29 tests passed. We checked the initial model, all archived input
detector scores and streaks through confirmation, and exact text
coverage. A terminal session ended early. A clean run from scratch
matched the eight completed stage files by value. A second full run
checked scores, traces, weights and optimizers. This is one model seed
on fixed open passages, with an alarm developed on these texts.
