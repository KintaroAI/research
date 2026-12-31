# F510 · The correct old words worked after their positions moved closer

**Near and position tests passed. Original distant positions failed.**
[Plan](../tasks/00498-recsa-reopen.md) · [Checks](../tasks/00498-recsa-reopen.json)
· [Access](../dev/recsa_expose.py) · [Runner](../dev/recsa_reopen.py)
· [Tests](../dev/test_recsa_reopen.py) · [CPU recount](../dev/audit510_order.py)
· Source `cf621f08` · Recount `ef02231f` · Tag `exp/00510`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00510/001_reopen/verified.json)

**The same eight stored items solved 70 of 128 interrupted pairs
at their original story distance and zero at their real distance
in the interrupted prompt.** The wrong group solved zero at either
distance. Supplying the correct address alone failed for this reader.

## What changed

Take [F506](../00506-recsa-aging/README.md)'s frozen Age4 reader.
On the [F431](../00431-recsa-distance/README.md) 16K interrupted
questions, replace the one mean containing the edited name with
eight exact keys and values. It represented 512 IDs with prior
weight eight. The exact items take one each. This omits the other
504 items from this read and adds seven active entries. Make this
change only at the question, across four layers and all heads.
The query state evolves separately in each condition. No fitting.

True uses the aligned eight containing the name. Wrong flips bit
six of the group start within the same mean. Both take True's rotary
slots. Old uses real positions, with 15,418–15,727 intervening IDs.
Near advances the slots by the exact interruption length of 15,360,
leaving 58–367. These virtual slots overlap local keys, which remain
in place. Values keep their original context. Neither source group
straddled the insertion. Four displaced groups contained a candidate
name and some could carry information from the cue indirectly.

| Read | Pairs /128 | First /256 | Positive shifts /128 | Median influence, bits | Peak attention at cue offset |
|---|---:|---:|---:|---:|---:|
| Unchanged Age4 | 0 | 18 | 51 | 0.000 | — |
| WrongOld | 0 | 18 | 56 | 0.000 | 0.142% |
| TrueOld | 0 | 18 | 82 | 0.011 | 0.108% |
| WrongNear | 0 | 17 | 50 | 0.000 | 0.389% |
| TrueNear | 70 | 79 | 128 | 5.568 | 11.873% |

A pair requires favoring the matching name over its alternative
on both edits. First uses the full vocabulary on each edit. Only
25 TrueNear pairs got both full-vocabulary choices right. Influence
is half the shift in log₂ odds between edits. Peak averages the
greatest single-head weight across layers for each input. Wrong
uses the same offset in the displaced group.

TrueNear gained 70 [59, 81] pairs over each control. The interaction
between content and apparent distance was also +70 [59, 81]. These
are paired 95% bootstrap intervals over stories, 5,000 draws with
seed 5101. Exact Age4 replay on intact 16K examples gave 83 wins,
77 overlapping the 78 Dense wins at 4K. TrueNear shared 64 wins
with intact Age4. In an exploratory split it solved 50/84 stories
where the edited name and answer shared a token ID and 20/44 where
one occurrence included a leading space.

## Limits and verification

[F438](../00438-recsa-force/README.md)'s learned tree solved 45/128
with a forced route at 16K. It used a different reader, local ranks
and a different allocation of exact reads. This comparison cannot
identify which of those differences matters. We supplied the right
group, read time and the exact duration of an artificial interruption.
This is an access diagnostic on reused open stories. [F511](../00511-recsa-fixedage/README.md)
tests a fixed distance without the interruption length.

Use the [Makefile](Makefile), GPU 0, F146 cache and listed archives.
Run `make test preflight` in a fresh output directory, inspect and
admit, then `make run verify`. The first setup check assumed both
name occurrences used the same ID. It [stopped before scoring](/home/user/data/research/llm-fundamentals/exp_00510/leading-space.log).
We checked decoded spelling across one optional space and kept
every original ID. Literal phase and weight checks, invisible
suffix edits and exact reference forecasts passed.

A new process reproduced all arrays exactly. The original CPU
audit combined four log scores in another order, changing some
near-zero shifts by up to 1.8 × 10⁻¹⁵ bits. The [corrected recount](/home/user/data/research/llm-fundamentals/exp_00510/recount.log)
forms both odds first and verifies the original calculation within
10⁻¹³ bits. The scores, paired wins and decisions stayed unchanged.
Both development suites passed.
