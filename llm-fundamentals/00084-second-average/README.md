# F00084 · A second initialization for the slower average

**Complete · Both orders passed · 2026-12-27** · [Plan](../tasks/00071-second-average.md) · [Code](../dev/second_average.py) · [Makefile](Makefile)

**The second pair kept the earlier skill in both reading orders.**
On returns, competition saved 0.08772 and 0.09251 bits per character
against one learner. Against two learners that always updated the
original, the savings were 0.05703 and 0.05426.

[Explore the measurements](/home/user/data/research/llm-fundamentals/exp_00084/comparison.html) · [Full results](/home/user/data/research/llm-fundamentals/exp_00084/summary.json) · [Compare the starts](/home/user/data/research/llm-fundamentals/exp_00084/audit.json)

## Same documents, new weights

Repeat [F00078](../00078-slower-average/README.md) from the initial
weights of [F00067](../00067-second-opening/README.md), seed 2841.
All excerpts, their document order, detector and probes are unchanged.
S is normalized Shakespeare and G is GPT-4 TinyStories. Each order
has 6,144 excerpts from each source followed by 32 alternating visits
of 64 fresh excerpts. Each excerpt has 128 targets. There is no
training replay, text name or switch cue.

The original predictor (Live) collects a running weight average
with a 128-update half-life. A letter-transition detector sees 32
consecutive high readings after 83 SG or 75 GS new excerpts. The
average then becomes a learner (Saved). The original learning rate
is 0.001. Both learners then use 0.0001 with the same warmup rules
as before. Both forecast and prior errors shift their vote. Fixed
updates only Live. Single measures that same learner alone. Winner
updates the predictor with the lowest loss on the completed excerpt.

## Did the old skill survive?

All scores in bits per character. Lower is better. Before is Live
before the first change. The alarm comes 83 or 75 updates later.

| Order | Earlier test | Before | Live at alarm | Saved at alarm | Pair at alarm |
| --- | --- | ---: | ---: | ---: | ---: |
| SG | Original S | 2.82426 | 3.07837 | 2.72383 | 2.72863 |
| SG | Later S | 2.77891 | 3.04452 | 2.68400 | 2.68880 |
| GS | Original G | 2.28251 | 2.45397 | 2.16155 | 2.16506 |
| GS | Later G | 2.22782 | 2.43932 | 2.10253 | 2.10641 |

The five middle columns below are measured after 6,144 excerpts
of the second source, before the first return. The final column is
the Winner pair after all visits.

| Order | Test | Before | Single | Fixed pair | Winner Live | Winner Saved | Winner pair | After visits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG | Original S | 2.82426 | 3.04797 | 2.72165 | 3.05113 | 2.71964 | 2.71865 | 2.66390 |
| SG | Original G | 2.83770 | 2.05799 | 2.05762 | 2.06069 | 2.54577 | 2.05923 | 2.03192 |
| SG | Later S | 2.77891 | 3.00212 | 2.68183 | 3.00478 | 2.68214 | 2.68087 | 2.61897 |
| SG | Later G | 2.84996 | 2.00673 | 2.00835 | 2.00873 | 2.55370 | 2.00968 | 1.97850 |
| GS | Original S | 3.26095 | 2.68364 | 2.68644 | 2.68381 | 3.09401 | 2.68651 | 2.64682 |
| GS | Original G | 2.28251 | 2.46299 | 2.15167 | 2.46348 | 2.16155 | 2.15205 | 2.08951 |
| GS | Later S | 3.24554 | 2.63166 | 2.63433 | 2.63179 | 3.07163 | 2.63439 | 2.60211 |
| GS | Later G | 2.22782 | 2.45799 | 2.09677 | 2.45874 | 2.10272 | 2.09722 | 2.02332 |

Winner improved every first-source score by at least 0.09803 before
any return compared with the pre-change Live. Its smallest gains on
the second source were 0.77847 and 0.57444. The largest second-source
cost against Fixed was below 0.00161. Fixed also kept the earlier
skills. The test of who should keep learning matters most on returns.

## Who trained on the fresh visits?

| Order | Single | Fixed pair | Winner pair | Saved on first text | Live on second |
| --- | ---: | ---: | ---: | ---: | ---: |
| SG | 2.32595 | 2.29526 | 2.23823 | 1,018 / 1,024 | 1,020 / 1,024 |
| GS | 2.35231 | 2.31406 | 2.25980 | 994 / 1,024 | 1,024 / 1,024 |

During the second source Saved took 124 of 6,061 updates after the
alarm in SG and 20 of 6,069 in GS. On return it took almost all
first-source updates. Both orders cleared the return margins of
0.03 against Single and Fixed. Online scores include errors before
each update.

## Checks and limits

Run `make test run verify page` with F00064, F00067, F00071 and
F00078 available. All 34 tests passed. The initial model hashes
matched F00067 and differed from F00078. The input detector values
and streaks matched F00078 through recruitment in both orders.
Full repeats compare weights, optimizer states, traces, choices and
outputs. The viewer passed 1,024 block selections.

This is a second initialization of the 128 setting. There is no
matched 32-update run for this seed. Both starts used the same
documents and open tests. Performance against a pre-change Live
score cannot tell us how much the average itself lost while waiting.
