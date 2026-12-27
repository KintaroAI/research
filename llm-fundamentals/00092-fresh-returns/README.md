# F00092 · Does the budget survive new return passages?

**Complete · One of three returning story parents passed · 2026-12-27** · [Plan](../tasks/00079-fresh-returns.md) · [Code](../dev/fresh_returns.py) · [Makefile](Makefile)

**The cost limit failed twice on new text.** Training the returning
parent once every four wins still saved 370–383 of 1,024 optimizer
steps. The overall cost exceeded 0.01 bits per character in both
starts from seed 2701. All three cases beat freezing the parent
by at least 0.003. No old test came close to the 0.03 damage limit.

[Compare every visit](/home/user/data/research/llm-fundamentals/exp_00092/comparison.html) · [Measurements](/home/user/data/research/llm-fundamentals/exp_00092/summary.json)

## Change only the return text

Use the same three learners as [F00091](../00091-quarter-parent/README.md).
S is Shakespeare, G is GPT-4 TinyStories and X is GPT-3.5 TinyStories
with a and e exchanged. The two letters in each start give the original
order before X. At a sustained warning in X, a copy of one of the two
learners joined them. That original is the parent. Restore the same
weights, optimizer states, clocks and forecast probabilities after
512 X excerpts. Parent identity comes from the split. Source names
and the evaluation roles are hidden from the models.

Continue on 16 visits of 64 excerpts, alternating G and X from G.
Each excerpt starts with one character and has 128 targets. The three
models forecast every character. Their votes carry across all visits.
After forecasting each excerpt the most accurate learner can update
at 0.0001. All winners learn with **Live**. On a parent win, **Skip**
spends no step and **Quarter** spends one only on every fourth such
win. The counter continues across visits. S stays absent.

Use 5,000 training records from data03 starting at offset 20,000.
Screen both spellings against the earlier training, first returns,
open probes and the other new stream for contiguous matches of at
least 128 characters at any offset. This excluded ten 128-character
blocks from the GPT-3.5 material and none from GPT-4. Shuffle the
selected G and X excerpts separately with seeds 2913 and 2914.
No training replay within a path. All starts share these passages.

## What held up

Lower forecast cost is better. Each score is measured before learning
from the corresponding excerpt. Worst test is the largest cost increase
from the starting state on any of five open tests. Negative means all
five improved.

| Start | Rule | G | X | Overall | Steps | Worst test |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2701 SG | Live | 2.02539 | 2.16002 | 2.09270 | 1,024 | +0.00060 |
| 2701 SG | Skip | 2.05775 | 2.16002 | 2.10888 | 515 | +0.00198 |
| 2701 SG | Quarter | 2.04830 | 2.16000 | 2.10415 | 641 | +0.00095 |
| 2701 GS | Live | 2.01869 | 2.10355 | 2.06112 | 1,024 | −0.00381 |
| 2701 GS | Skip | 2.04761 | 2.10355 | 2.07558 | 531 | −0.00025 |
| 2701 GS | Quarter | 2.03977 | 2.10353 | 2.07165 | 654 | −0.00274 |
| 2841 GS | Live | 1.99441 | 2.01280 | 2.00361 | 1,024 | −0.00006 |
| 2841 GS | Skip | 2.02035 | 2.01278 | 2.01657 | 526 | +0.00081 |
| 2841 GS | Quarter | 2.01330 | 2.01278 | 2.01304 | 651 | +0.00107 |
| 2841 SG | Live | 1.96679 | 2.36219 | 2.16449 | 1,024 | +0.00182 |
| 2841 SG | Skip | 1.96679 | 2.36219 | 2.16449 | 1,023 | +0.00208 |
| 2841 SG | Quarter | 1.96679 | 2.36219 | 2.16449 | 1,023 | +0.00208 |

Only three starts had a returning G parent. The original and new
costs below are the extra bits per character against Live. New gain
is the reduction against Skip. The target was at most 0.01 cost,
at least 0.003 gain, at least a third of steps saved and no test
damage above 0.03 in each of the three.

| Start | Original cost | New cost | New gain | Parent steps / wins | Steps saved | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2701 SG | 0.00844 | 0.01145 | 0.00473 | 127 / 510 | 383 | Cost failed |
| 2701 GS | 0.00754 | 0.01053 | 0.00393 | 123 / 493 | 370 | Cost failed |
| 2841 GS | 0.00683 | 0.00943 | 0.00353 | 124 / 497 | 373 | Passed |

Every cost rose. On G alone, Quarter lost 0.01889–0.02292 against
Live. On X it improved by less than 0.00003. This matters when
choosing the budget. If preserving prediction quality on the returning
source is the goal, even the combined cost understates the penalty.
In 2841 SG the parent knew S. It won once. Quarter matched Skip
exactly and saved only one update.

## Verification and limits

Use `make test run verify page` after F00091 and its inputs. All 30
tests passed. The controls agreed through the first parent win and
Quarter matched Skip up to the fourth parent decision or the end.
All 12 trajectories reached 1,024. The repeat checked choices,
predictions, probes, weights, optimizer states and clocks. The
viewer passed 192 visit selections.

Two sets of passages from the same corpus, shared initialization
histories, short alternating visits, and one artificial spelling
change. This measured optimizer step counts only. All three models
still forecast. The two sets do not give independent estimates of
performance on other text.
