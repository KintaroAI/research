# F521 · A probability trigger lost 37 of 88 distant answers

**Negative on recall. The ordinary loss limits passed.**
[Plan](../tasks/00509-recsa-trigger.md) · [Checks](../tasks/00509-recsa-trigger.json)
· [Runner](../dev/recsa_trigger.py) · [Temporary reads](../dev/recsa_temporary.py)
· [Policy](../dev/recsa_trigger_scores.py) · [Tests](../dev/test_recsa_trigger.py)
· [Independent audit](../dev/audit521.py) · Source `9ce6641a` · Tag `exp/00521`
· [Results](/home/user/data/research/llm-fundamentals/exp_00521/001_trigger/verified.json)

A fixed gate called for memory on **1,000 of 15,360** ordinary
predictions. The same gate kept only **51 of the 88** distant pairs
solved by always retrieving. Requiring low confidence as well reduced
this to 24. Waiting until the reader expects a name can leave it
unaware of exactly the missing detail it needs.

## A decision at each visible prefix

Freeze the [F516](../00516-recsa-transferage/README.md) reader and
locator. The temporary read replaces one pooled position by eight
original keys and values, positioning their keys 128 to 121 subwords
back. Group names by their surrounding masked words using F441
context vectors. Search with the original width-eight beam. Only
records with visible context and a center at least 512 subwords
back can enter the search. Preserve the unchanged history for the
next step. An earlier temporary decision cannot affect this one.

* **Age4** reads four previous blocks and the current partial block
  exactly, plus the [older summaries](../00506-recsa-aging/README.md).
* **Always** selects the temporary read. **Equal** gives each
  next-word distribution half the probability.
* **Trigger** uses Equal only when Age4 gives the 404 capitalized
  IDs a total probability of at least .10, following
  [F459](../00459-recsa-ordinary/README.md). Otherwise it uses Age4.
* **Switch** uses Always on the same calls. **Uncertain** uses Trigger
  only if no single word already has probability .5 or higher.

All policies use identical observed text. The decision sees no question
time, placement, answer options, target, alternate edit or search score.
We computed both branches offline to measure their effects. Call counts
describe what each rule would request. They exclude building the index
and the first forecast required to make the choice.

## Ordinary text

Use the final 128 positions in each of the same 120 disjoint windows
of 16,385 IDs as F459. The reader observes the real previous tokens.
Intervals use 5,000 seeded paired draws of whole windows.

| Policy | Calls | Bits/ID | Change on 588 name-like IDs | First correct | Previously correct lost |
|---|---:|---:|---:|---:|---:|
| Age4 | 0 | 2.014312 | — | 9,983 | 0 |
| Always | 15,360 | 2.017027 | +.00558 | 9,985 | 59 |
| Equal | 15,360 | 2.014911 | +.00095 | 9,981 | 34 |
| Trigger | 1,000 | 2.014495 | +.00154 | 9,985 | 7 |
| Switch | 1,000 | 2.014869 | +.00558 | 9,984 | 12 |
| Uncertain | 373 | 2.014309 | −.00069 | 9,985 | 7 |

Trigger cost **+.000183 [−.000072, +.000458]** bits overall and
**+.00154 [−.00290, +.00638]** on names. The upper limits were
.002 and .05. Assigning the same number of Equal calls uniformly
within each window would cost +.000037 and +.00016 in expectation.
Trigger required 120,172 remote scores versus 1,846,785 for Always.

Ninety name-like targets had no eligible remote record of the same
spelling under the detector. Trigger still requested 76 reads, adding
.01053 [.00107, .02241] bits per such target. It changed zero first
choices on that subset. Missing a matching spelling says little about
other relevant evidence. This is a limited check of absent sources.

## Applying the same rule to paired questions

The [F516 pairs](../00516-recsa-transferage/README.md) sample one
annotated prediction each. Change the earlier name and require both
answers to beat the alternative. Both first requires each answer to
beat the entire 10,000-ID vocabulary. The same 15,360 unrelated IDs
either interrupt the story or precede it. Parentheses count overlap
with Always on interruptions and Age4 on intact stories.

| Policy | Interrupted /384 | Both first | Intact /384 | Both first | Calls interrupted / intact out of 768 |
|---|---:|---:|---:|---:|---:|
| Age4 | 0 | 0 | 295 | 154 | 0 / 0 |
| Always | 88 | 31 | 277 (274) | 144 (142) | 768 / 768 |
| Equal | 87 (87) | 16 (16) | 286 (285) | 147 (146) | 768 / 768 |
| Trigger | 51 (51) | 13 (13) | 289 (288) | 147 (146) | 498 / 629 |
| Switch | 52 (52) | 23 (23) | 278 (277) | 144 (142) | 498 / 629 |
| Uncertain | 24 (24) | 7 (7) | 292 (291) | 150 (150) | 223 / 233 |

We required 90% of each reference set, including 80 interrupted pairs
and 28 interrupted both-first successes. Even **Equal on every token**
kept only 16 of 31 full-vocabulary wins despite preserving 87 of 88
paired preferences. This separates the cost of blending answers from
the cost of missing an opportunity to retrieve. Next, test a broader
trigger with a hard choice under the 15% call limit.

## Checks and limits

Run the [Makefile](Makefile) with the listed source archives and F146
cache on a 4090. Use a fresh OUT for test and preflight, inspect and
admit, then run and verify. Initial and final qualification recreated
the same paired forecasts while the CPU audit was being completed.
All archived paired first choices and two-name scores agreed. The
parallel ordinary read and direct single queries agreed on their top
tokens at three positions. Absolute logit differences reached .125
under BF16 execution, within the .25 check. Changing future records
and tokens left earlier outputs unchanged.

These are reused open data. The detector covers a limited set of names.
This measures next-token decisions on a fixed history. It cannot
establish safety during free generation, where a different prediction
may change the rest of a story.

A fresh process regenerated both paired and ordinary outputs exactly.
The independent CPU audit reproduced all 15,360 tree proposals,
eligibility, calls, loss intervals, retained answers and decisions.
Both development test runs passed.
