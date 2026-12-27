# F00055 · Two skills from a cold start

**Complete · 2026-12-27** · [Plan](../tasks/00042-cold-start.md) · [Code](../dev/cold_start.py) · [Makefile](Makefile)

**Both orders missed the change. Even giving the learner the true switch
time failed to produce two specialists.** The moving average took over
96.6% of the new updates in one order and 99.4% in the other. It kept
winning even when the old text came back. A single learner predicted
the returns better in both cases.

[Examine the alarm and each visit](/home/user/data/research/llm-fundamentals/exp_00055/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00055/summary.json)

## What changed

[F00053](../00053-long-absence/README.md) started with a mature Transformer.
This time one randomly initialized 562,176-parameter Transformer trained
on a single pass of each text. S is normalized Shakespeare and G is
GPT-4 TinyStories. One update followed each excerpt of 128 targets.
Each text supplied 6,144 excerpts, with disjoint targets and the first
shuffle from F00033. After that came 32 alternating visits to fresh
passages of 64 excerpts each. Both orders started from the same weights.
No experience replay. The low rate of 0.0001 applied from the beginning,
with a 64-update warmup per optimizer.

The learner tracked an exponential average of its weights with a half-life
of 32 updates. Its alarm monitored observed loss less forecast entropy.
It compared the latest four readings with the preceding 128, requiring
a rise above both 0.1 bits and three reference standard deviations.
Both alarms stayed silent throughout the first source and the following
32 excerpts. These were failures under the plan.

| Order | Last 128 mean | Their SD | Next 32 mean | Result |
| --- | ---: | ---: | ---: | --- |
| SG | −0.0545 | 0.1465 | −0.0434 | Missed |
| GS | −0.0675 | 0.1863 | +0.2043 | Missed |

These means describe the adjusted losses around the change. The alarm
tested successive four-excerpt windows. In SG even the original held-out
stories were easier than Shakespeare before the switch. In GS the cost
jumped, yet the threshold was too high to trigger.

## If we supply the boundary

All two-branch results below use the planned diagnostic. Rewind to just
before the change, keeping the optimizer of the original learner (Live)
and giving its running average (Saved) a new optimizer. No learning on the
32 detection trials carries over. Each excerpt receives one update in
the scored run. **Fixed** always trains Live. **Single** uses that Live
model alone. **Winner** trains whichever branch predicted the observed
excerpt better. Paired forecasts mix both branches according to earlier
errors with a 1/256 switch probability per character. No source label
enters the predictions or assignment of updates.

Scores are bits per byte on the original and later open probes, lower
is better. Before is the original learner at the switch. Middle columns
show the end of the second text, before either source returns. The last
column shows Winner after all visits.

| Order | Test | Before | Single | Fixed pair | Winner Live | Winner Saved | Winner pair | After visits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG | Original S | 3.17894 | 3.22976 | 3.07937 | 3.25636 | 3.23080 | 3.14853 | 2.96525 |
| SG | Original G | 3.09776 | 2.37124 | 2.37414 | 3.05995 | 2.38378 | 2.38724 | 2.33948 |
| SG | Later S | 3.18231 | 3.23680 | 3.07782 | 3.24917 | 3.23875 | 3.13934 | 2.96421 |
| SG | Later G | 3.13652 | 2.32710 | 2.33027 | 3.10458 | 2.34266 | 2.34593 | 2.30997 |
| GS | Original S | 3.39989 | 2.85757 | 2.86097 | 3.39137 | 2.86042 | 2.86436 | 2.82772 |
| GS | Original G | 2.82574 | 2.85754 | 2.71737 | 2.97079 | 2.86103 | 2.81249 | 2.55824 |
| GS | Later S | 3.39672 | 2.84812 | 2.85143 | 3.38054 | 2.85050 | 2.85399 | 2.81281 |
| GS | Later G | 2.81743 | 2.89033 | 2.72987 | 2.96513 | 2.89350 | 2.83402 | 2.55561 |

Single lost only 0.032–0.073 on the familiar probes. In the warm run it
lost 0.408–0.616. The weaker cold start gave the second learner much
less to protect. Winner still met all the final probe limits. On the
familiar text the pair could beat both its own branches individually,
even when neither preserved the original performance.

## One branch dominated both texts

| Order | Saved on new text out of 6,144 | Saved on 1,024 familiar returns | Saved on 1,024 other returns | All returns Single | Fixed pair | Winner pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SG | 5,938 | 996 | 1,024 | 2.60956 | 2.60931 | 2.62518 |
| GS | 6,105 | 975 | 1,024 | 2.64524 | 2.64567 | 2.65719 |

In the initial 512 novel updates alone, Saved won 481 and 492. During
all 6,144, the winning branch changed 381 times in SG and 76 in GS.
During returns it changed 45 and 78 times. Occasional switches can coexist
with near-total dominance. The raw trace fields named wrong and lag
compare with the convention that Saved should have kept the first skill.
They measure departures from that assignment, not character errors.

On the returning S and G visits respectively, Winner scored 2.84417 and
2.40619 in SG, then 2.73274 and 2.58164 in GS. Single did better on
every one of these four comparisons. Overall Winner cost an extra 0.01562
and 0.01195 versus Single, missing the required 0.03 gain. We saw no
support for forcing a second branch at this stage.

## Verification and limits

Run `make test run verify page` using the F00033 and F00040 texts.
The 24 tests passed. The second full training verified every model,
optimizer, alarm reading, decision and trajectory. A separate vectorized
calculation verified the missing alarms. This is one random seed and
two orders of the same open texts. Several things changed from F00053,
including the amount of initial training, batch size and the schedule
of returns. The low initial rate may also matter. Test that separately.
