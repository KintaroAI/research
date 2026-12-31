# F512 · Learned addresses recovered eight interrupted names at age 256

**Gap gain below target. Intact retention passed. Grouping missed.**

[Plan](../tasks/00500-recsa-relocate.md) · [Checks](../tasks/00500-recsa-relocate.json)
· [Runner](../dev/recsa_relocate.py) · [Attention](../dev/recsa_deliver.py)
· [Decisions](../dev/relocate_results.py) · [Tests](../dev/test_recsa_relocate.py)
· [CPU audit](../dev/audit512.py) · Source `d1e9301b` · Tag `exp/00512`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00512/001_relocate/verified.json)

**The content tree found the right group in 32 of 128 stories.
The reader solved eight of those when the keys appeared closer,
and zero at the actual positions.** The net gain of eight
[3, 14] against both controls fell below the required ten.
On intact stories the reader kept 81 of Age4's 83 wins,
clearing the safety floor of 75.

## A visible question, an unknown address

Take the 128 open [F431](../00431-recsa-distance/README.md)
stories and change an earlier name A to B, leaving all other
inputs fixed. Score the next ID at a specified question. Each
name takes one subword ID. Each prompt spans 16,384 positions.
**Lead** puts 15,360 unrelated IDs before the story. **Gap**
puts the same text between the two mentions. A strict win
requires favoring A over B in the first prompt and B over A
in the second. First counts correct choices over the full
10,000-wordpiece vocabulary across the 256 prompts.

The [F441](../00441-recsa-locate/README.md) detector searches
for single-ID capitalized words at least 512 IDs back. Its
frozen learned locator matches masked contexts against the
last 32 visible IDs. **Scan** checks every eligible context.
[F444](../00444-recsa-index/README.md)'s **Group**, **Time**
and **Shuffle** search balanced binary trees with a beam of
eight. They order leaves by content, time or a fixed shuffle.

We reconstructed every search input, verified it against
the earlier archive, then reused the top addresses and work
counts. The detector and locator received identical inputs
for both edits. The reader gets the actual earlier words.
Neither component receives an answer, the true address or
a signal telling it where the extra text went.

## What the reader sees

Keep [F506](../00506-recsa-aging/README.md)'s Age4 weights
and all its computations up to the question. At that one
position, in each of four heads and four layers, locate
the summary containing the proposed address. Replace that
summary with the eight exact keys and values in the aligned
block of eight. The original summary has prior weight eight,
each exact item weight one. Any other items in the summary
lose this direct path to the question.

We generalized [F510](../00510-recsa-reopen/README.md)'s
intervention to every summary size, including the second half
of the prompt. The eight keys receive the rotary positions
from question minus 256 to question minus 249. These coincide
with real recent keys, all of which remain visible. **GroupOld**
uses the same Group proposal at its actual positions. If the
proposal is already in Age4's exact band, leave the reader
unchanged. This applies identically in Lead and Gap.

## Interrupted stories

Here the changed word is 15,418–15,727 IDs before the question.
Hit counts correct aligned blocks, and Both requires two correct
first choices over the full vocabulary. All recovered pairs
came from correct addresses. Brackets show paired 95% intervals
from 5,000 resamples of whole stories with seed 5121.

| Search | Hits /128 | Wins /128 | First /256 | Both /128 | Gain vs Age4 | Comparisons |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Age4 | — | 0 | 18 | 0 | — | 0 |
| GroupOld | 32 | 0 | 18 | 0 | 0 [0, 0] | 15,384 |
| Group | 32 | 8 | 23 | 3 | 8 [3, 14] | 15,384 |
| Time | 20 | 3 | 20 | 1 | 3 [0, 7] | 15,393 |
| Shuffle | 30 | 10 | 22 | 2 | 10 [5, 16] | 15,408 |
| Scan | 42 | 10 | 22 | 3 | 10 [4, 16] | 81,706 |

Group solved five more than Time [0, 10] and two fewer than
Shuffle [−8, 3.025]. We required positive gains and lower
bounds over both. Scan also solved two more than Group,
with the Group difference [−6, 2]. These controls show no
clear benefit for sorting by content under this intervention.

In a post-scoring cross-check, whenever a proposed block was
correct, all name scores and first choices matched
[F511](../00511-recsa-fixedage/README.md)'s supplied-address
results at 256 exactly. That reference solved 39 of 128 on
the whole panel. Group reached eight of those 39 opportunities.
Even the exhaustive scan reached only ten.

## Intact stories

Here the names are only 58–367 IDs back and already visible
in the ordinary band. They fall outside the searcher's
eligibility rule. The intervention can bring a distractor
closer in these cases.

| Search | Wins /128 | Same /83 | First /256 | Both /128 | Gain vs Age4 | Comparisons |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Age4 | 83 | 83 | 114 | 41 | — | 0 |
| GroupOld | 83 | 83 | 113 | 40 | 0 [0, 0] | 15,409 |
| Group | 83 | 81 | 114 | 40 | 0 [−4, 4] | 15,409 |
| Time | 83 | 82 | 117 | 42 | 0 [−3, 3] | 15,385 |
| Shuffle | 81 | 81 | 114 | 41 | −2 [−5, 0] | 15,419 |
| Scan | 84 | 82 | 115 | 41 | 1 [−2, 5] | 81,858 |

Time fell back once and Shuffle three times, all on Lead.
Every proposed Group address was eligible, including 46
outside the first half of Gap and 70 outside Lead's first
half. We made no choice using the actual placement.

## Limit and next test

These are repeatedly studied open stories with a known query
time, single-token names, artificial interruptions, a fixed
detector and one learned locator. There was no fitting here.
The true name was unnecessary for choosing a block, but the
reader still needs help identifying when to ask. [F515](../00515-recsa-closer/README.md)
keeps the learned addresses and tests a virtual age of 128,
prompted by F511's exploratory result on these stories.

## Work and verification

Each placement has 128 distinct searches, with the same
result for both edits. Counts are vector comparisons inside
the learned index. They exclude formation of mention keys,
index construction and the reader. The query-specific read
adds seven active entries per head when a group is opened.
We ran full histories for each variant and calculated the
replacement at the question alongside ordinary Age4. The
eager implementation also calculates unused entries on the
four local fallback cases. These are quality tests. No
wall-time comparison was made.

Use the [Makefile](Makefile) on GPU 1 with the listed archives
and F146 cache. Start with a fresh OUT, run
`make test preflight`, check the controls and obtain admission
before `make run verify`. The 4090 reproduced every Age4
reference score and first choice from the 3090, well within
the .25-bit tolerance and two-choice limit per placement.

Checks covered suffix edits after the question, old and
nearby rotary slots against F510, the local fallback, the
8,192-ID boundary and all archived search inputs. After the
initial pass, we saved summary ranges and prior weights for
the CPU audit. Requalification refused to overwrite the first
setup. We archived that evidence and qualification passed
with a fresh setup.

Fresh replay reproduced all arrays exactly. The CPU audit
reconstructed prompts, candidate selections from the archived
ranks, every summary boundary, prior mass and fallback, then
recounted answers, paired intervals and decisions. Both
development suites passed.
