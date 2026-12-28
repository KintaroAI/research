# c/00045 · Same move totals, different order

**Complete · 2026-12-27** · Source `c/00045` (`904afe9c`) · [Plan](../tasks/00036-matched-moves.md) · [Experiment](../dev/matched_moves.py) · [Parser](../dev/count_parser.py) · [Reproduce](Makefile)

**The frozen parser used order to recover action groups.** It found
every boundary on both sides of **99.43%** of matched pairs under the
planned weighting. Even when the counts of adjacent moves matched too,
it got both group counts right in 11,226 of 11,366 pairs. All three
individual errors repeated one mistake from [C44](../00044-variable-count/README.md).

[Interactive comparison](/home/user/data/research/column/exp_00045/001_matched/comparison.html) · [Coverage](/home/user/data/research/column/exp_00045/coverage.log) · [Scores](/home/user/data/research/column/exp_00045/001_matched/summary.json) · [Recorded choices](/home/user/data/research/column/exp_00045/001_matched/evidence.json) · [Audit log](/home/user/data/research/column/exp_00045/verify.log)

## Which strings could we compare?

In C44, knowing just the numbers of A and B moves could explain up to
338/384 frozen counts with hindsight. Here each pair has identical
totals and different counts of groups. For example, both of these
strings have nine As, six Bs and even the same numbers of adjacent
`AA`, `AB`, `BA` and `BB` moves (4, 5, 4 and 1).

| Input to the parser | Original groups | Seed 0 | Seed 1 |
|---|---|---:|---:|
| `AABAABAABBABAAB` | `AAB AAB AAB BA BA AB` | 6 | 5 |
| `AAAABABABBABAAB` | `AAA AB AB AB BA BA AB` | 7 | 7 |

To compare them in the viewer, choose 9 A and 6 B. Select strings 7
and 6 on seed 0, or 6 and 5 on seed 1. The numbers refer to positions
in the two menus.

Before scoring, we enumerated every string made from the four original
groups `AB`, `BA`, `AAA` and `AAB` for the planned comparisons. No
word begins with another, so the original split is unique. We excluded
every raw string used for training or probing that seed in C44.
The two numbers in each side-by-side entry follow the group counts.

| Seed | A / B | Groups | Before exclusion | Unseen | All pairs | Max disjoint pairs |
|---:|---|---|---|---|---:|---:|
| 0 | 10 / 4 | 5 vs 6 | 40 / 240 | 9 / 187 | 1,683 | 9 |
| 0 | 9 / 5 | 5 vs 6 | 10 / 480 | 3 / 366 | 1,098 | 3 |
| 0 | 9 / 6 | 6 vs 7 | 160 / 448 | 139 / 339 | 47,121 | 139 |
| 1 | 10 / 4 | 5 vs 6 | 40 / 240 | 11 / 195 | 2,145 | 11 |
| 1 | 9 / 5 | 5 vs 6 | 10 / 480 | 0 / 371 | 0 | 0 |
| 1 | 9 / 6 | 6 vs 7 | 160 / 448 | 131 / 344 | 45,064 | 131 |

The unsupported 9 / 5 case on seed 1 contributed no examples. Each
method judged 1,043 strings once on seed 0 and 681 once on seed 1.
The seeds shared 527, leaving **1,197 distinct raw strings**. Crossing
each side with all its partners gives 97,111 pairs. They reuse strings
heavily, with at most 151 and 142 disjoint pairs within the two seeds.
The 14-move comparison has particularly few five-group examples.

## Frozen comparison

We kept the final weights and learned operations from C44 after 1,278
trials per seed. The parser receives one complete string at a time,
with its ends and the allowed piece lengths of two and three. All
twelve two- and three-move spellings and all three counts remain
available. It never sees the partner, matching criteria, original
dictionary, correct boundaries, cue or outcome. All updates are discarded.

- **Infer** uses learned spelling probabilities conditional on piece
  length. It averages their products over all legal length patterns
  for each count, chooses the most probable count, then takes its
  highest scoring split.
- **Blind** draws a count uniformly from five, six and seven, then a
  split uniformly for that count. We sorted inputs within each seed
  and shared the same two random draws per string across methods.
  Infer had no ties for the winning count or split.
- **Known** receives the correct count and uses the spelling weights
  it learned in C44 with that information. This gives a reference
  for how well boundaries can be recovered with the count supplied.

After grouping, the evaluator gives the start and width of a requested
replacement. Each method replaces those groups in its own split with
the operation it learned for the cue. A rotates a 6×6 tile clockwise by
90°, B mirrors it horizontally and AA turns it 180°. The six cues pair
each effect with a width of two or three. We tested every valid start
in the original split for every cue and read the final marked position
as a button. Missing groups count as wrong. We cycled through the 192
open C44 tiles per seed, one tile per string. A second score for Blind
keeps its random grouping and gives it Infer's learned operations.

## Results

For individual scores we averaged equally over the two sides of
each comparison. For pair scores we required both answers to be right
and crossed every member with all its partners. We averaged supported
comparisons equally within length, then lengths within seed, then
seeds. A fixed rule based only on A and B totals can get at most 50%
of individual counts right and cannot solve both members of any pair.

| Method | Count | Exact split | Both counts | Both splits | Intact intervals | Correct buttons |
|---|---:|---:|---:|---:|---:|---:|
| Infer | 99.71% | 99.71% | 99.43% | 99.43% | 99.79% | 99.77% |
| Blind | 37.01% | 5.46% | 13.51% | 0.25% | 22.57% | 15.32% |
| Blind with Infer's operations | 37.01% | 5.46% | 13.51% | 0.25% | 22.57% | 23.98% |
| Known | supplied | 100% | supplied | 100% | 100% | 100% |

All four planned comparisons passed separately for each length and
seed. The table gives Infer / Blind, using Blind with Infer's operations
in the last column. Even a random assignment told the two counts to
distribute between the members would get both right half the time.

| Seed | Moves | Count | Both counts | Both splits | Correct buttons |
|---:|---:|---|---|---|---|
| 0 | 14 | 100 / 42.68% | 100 / 16.98% | 100 / 0.55% | 100 / 27.39% |
| 0 | 15 | 100 / 33.43% | 100 / 11.17% | 100 / 0.03% | 100 / 21.14% |
| 1 | 14 | 100 / 36.13% | 100 / 13.05% | 100 / 0.23% | 100 / 23.49% |
| 1 | 15 | 98.85 / 35.82% | 97.71 / 12.83% | 97.71 / 0.18% | 99.07 / 23.90% |

**Raw totals** count each string once per seed, each substitution once
and each pair once. Larger groups contribute more, and pairs reuse
strings. Each interior cut must match a true offset. An
intact interval keeps its endpoints and group count even if its index
has changed. The button test uses the supplied index, so the two
measures can disagree.

| Method | Counts / 1,724 | Exact / 1,724 | Matched / proposed cuts (9,280 true) | Intact / 50,508 | Missing | Correct buttons / 50,508 |
|---|---:|---:|---:|---:|---:|---:|
| Infer | 1,721 | 1,721 | 9,274 / 9,277 | 50,448 | 18 | 50,442 |
| Blind | 596 | 58 | 4,034 / 8,643 | 10,596 | 6,036 | 7,293 |
| Known | supplied | 1,724 | 9,280 / 9,280 | 50,508 | 0 | 50,508 |

Blind with Infer's operations got 11,360 buttons right. Infer got both
counts and both splits right on 96,079/97,111 pairs. Blind got both
counts on 11,775 and both splits on 111. Restricting to pairs that
also match all four overlapping adjacent-move totals, Infer got both
counts on **11,226/11,366** versus **1,416/11,366** for Blind. This
rules out a fixed rule based on those totals alone. It leaves open
how far simple local spelling patterns can take us.

## Why three strings failed

Seed 0 recovered all 1,043 splits. Seed 1 recovered 678/681. Click
**Next Infer split error** to cycle through the three misses. Each
turned six groups into five by reading `BA BA AB` as `BAB AAB`.
The three strings caused 18, 25 and 23 wrong buttons respectively,
including six missing intervals each. Each also had 27 substitution
requests in total. The same merge caused both frozen errors in C44.

**After scoring**, we inspected the competing interpretations of the
first example above. The spellings outside the ambiguous region cancel
in the ratio of the two probability products. The correct split's
product was 21.03 times the five-group product on seed 0 and 15.11
times on seed 1. But six groups in 15 moves permit 20 length patterns,
and five groups permit only one. The parser averages over those
patterns. On seed 0 even the correct product divided by 20 beats
the five-group score. On seed 1 the other 19 terms add too little.

| Seed | Five groups | Six groups | Seven groups |
|---:|---:|---:|---:|
| 0 | 43.28% | 45.74% | 10.98% |
| 1 | 49.30% | 37.66% | 13.03% |

## Checks and next test

Run `make test verify` here against the archive, or
`make run verify OUT=/tmp/c45-fresh` with a new output directory and
`~/data/research/column/exp_00044/001_variable/` present. CPU Python
3.12.3. All 18 focused tests passed. The [independent verifier](../dev/verify_matched_moves.py)
enumerated binary strings, checked exclusions, tried every legal
split with exact fractions, executed primitive moves and counted pairs
directly. The [repeat](/home/user/data/research/column/exp_00045/repeat.log)
matched both JSON files, viewer and checksums byte for byte.
[Chromium](/home/user/data/research/column/exp_00045/browser.log)
checked 264 substitution examples and all Infer errors at each of
three widths. No training, tuning or closed exam was used.

**Next proposal.** Keep both C44 snapshots fixed and compare averaging
over splits with taking the best product for each count. Check for
regressions on every group count, especially where the number of legal
splits differs. Treat the five C44 and C45 errors as diagnostic. Reserve
other unseen strings to check whether a change helps beyond them.
This test still uses a prefix-free vocabulary, complete input strings,
familiar tile operations and supplied replacement positions and widths.
