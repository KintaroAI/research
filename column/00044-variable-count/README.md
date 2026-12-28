# c/00044 · Counting action groups at matched input lengths

**Complete · 2026-12-27** · Source `c/00044` (`500ad1b6`) · [Plan](../tasks/00035-variable-count.md) · [Parser](../dev/count_parser.py) · [Experiment](../dev/variable_count.py) · [Reproduce](Makefile)

**The parser could distinguish five, six and seven action groups in
strings of the same length.** It chose the right count on 2,458/2,556
trials (96.17%) versus 847/2,556 (33.14%) for random grouping.
A length-only rule scores exactly one third. With
learning off it recovered all cuts on 382/384 probe draws and applied
the learned operations correctly on 2,294/2,304 substitutions. Both
missed splits merged the same three pieces into two.

[Interactive comparison](/home/user/data/research/column/exp_00044/001_variable/comparison.html) · [Scores](/home/user/data/research/column/exp_00044/001_variable/summary.json) · [Trial archive](/home/user/data/research/column/exp_00044/001_variable/evidence.json) · [Audit log](/home/user/data/research/column/exp_00044/verify.log)

In the viewer, seed 0 trials 9, 40 and 14 show these three correct
decisions. All three inputs contain exactly 14 moves.

| Trial | Groups | Split chosen before the update |
|---:|---:|---|
| 9 | 5 | `BA AAA AAB AAB AAB` |
| 40 | 6 | `AAA AB AAA AB BA BA` |
| 14 | 7 | `AB AB AB BA AB AB AB` |

## What varied

[C43](../00043-unknown-count/README.md) hid the count, but the
generator always used six calls. Here, for each of two seeds we
shuffled 213 copies of every combination of 14 or 15 moves and five,
six or seven calls. This gives **1,278 trials per seed**. Within each
combination we randomly ordered the lengths and sampled uniformly
from the two spellings of each length. The true pieces were `AB`,
`BA`, `AAA` and `AAB`. The parsers started with all twelve possible
two- and three-move pieces equally familiar.

We kept C43's open tiles, frozen primitive maps, earlier calls and six
anonymous cues. Each trial used a new action draw and new hidden
positions. A turns a 6×6 tile 90° clockwise, B mirrors it left to right
and C reads the marked position as a button. For each cue, the
simulator replaced two or three consecutive calls by a quarter turn,
reflection or half turn. It returned one bit for whether the final
button stayed the same. Only the operation learner saw those bits.

- **Infer** uses the unchanged C43 parser. It scores spellings from
  earlier trials, normalized separately for pairs and triples. It
  averages their probability products across legal length patterns
  for each count, then selects the best split within the most probable
  count. It adds expected spelling uses over all splits after deciding.
- **Blind** draws a count uniformly and then a split uniformly given
  that count. It computes the same frequency updates and ignores them
  in its decisions.
- **Known** gets the true count for both choice and update. It learns
  the boundaries within that count. It receives no spellings or cuts.

Each parser sees the complete current string with trial edges and
allowed lengths. It chooses once before the update for all six cues.
The [operation learner](../dev/learned_cuts.py) counts every contiguous
window and pools windows with the same board effect and number of calls.
For each cue it chooses the class whose occurrences correlate most
strongly with success. All three arms use the same tiles, trials, bits,
tie draws and checkpoints.

## Count and split recovery

Each entry in the count columns is out of 639 trials. First appearances
are defined within a seed. Their frequency varies because, for example,
five triples can spell only 32 different strings. We therefore average
the first-seen rates equally across the six cases per seed. For the
exact-split criterion, exclude the two cases in which the true count
fixes every cut. These are 14 moves in seven pairs and 15 in five triples.

| Seed | Method | Counts at 14 | Counts at 15 | First-seen count, six cases | First-seen exact, four unforced cases |
|---:|---|---:|---:|---:|---:|
| 0 | Infer | 623 | 621 | 96.76% | 95.35% |
| 0 | Blind | 201 | 208 | 28.16% | 4.58% |
| 0 | Known | 639 | 639 | supplied | 99.75% |
| 1 | Infer | 605 | 609 | 93.02% | 87.35% |
| 1 | Blind | 228 | 210 | 34.80% | 4.00% |
| 1 | Known | 639 | 639 | supplied | 99.62% |

Both planned tests passed on each seed. The mean first-seen count
accuracy was **94.89% versus 31.48%** for Blind. Mean exact recovery
on unforced cases was **91.35% versus 4.29%**. Known reached 99.68%.
Pooling first appearances instead, Infer got 1,584/1,680 counts and
1,547/1,680 exact splits. It got 874/876 repeats exactly right. Blind
got 132 first appearances and 227 repeats exactly right, Known 1,675
and 876.

The following table pools both seeds. Each count column is out of
426 trials. An intact span has both correct endpoints and the original
call count. There are 2,556 hidden spans per row, one for each cue
on every trial. A star marks forced boundaries given the count.

| Moves / calls | Infer count | Blind count | Infer exact on first appearances | Infer intact spans | Intact on successes |
|---|---:|---:|---:|---:|---:|
| 14 / 5 | 422 | 135 | 224/232 | 2,522 | 304/311 |
| 14 / 6 | 380 | 148 | 327/385 | 2,310 | 300/321 |
| 14 / 7 * | 426 | 146 | 213/213 | 2,556 | 215/215 |
| 15 / 5 * | 422 | 141 | 59/63 | 2,532 | 320/324 |
| 15 / 6 | 386 | 132 | 349/396 | 2,323 | 312/344 |
| 15 / 7 | 422 | 145 | 375/391 | 2,496 | 273/279 |

Six-call trials accounted for 86 of 98 count errors. Overall Infer
underestimated the count 36 times and overestimated it 62 times. It
matched 12,504 of 12,780 original cuts in 12,807 proposed cuts.
It kept 1,724/1,794 successful spans intact versus 467 for Blind
and 1,791 for Known.

## Operation learning and frozen use

Count and exact totals are cumulative for Infer. The last three columns
give correct cue effects out of twelve across the two streams.

| Trials per seed | Right count | Exact split | Infer | Blind | Known |
|---:|---:|---:|---:|---:|---:|
| 64 | 86/128 | 72/128 | 6 | 4 | 8 |
| 256 | 444/512 | 407/512 | 12 | 3 | 12 |
| 640 | 1,189/1,280 | 1,152/1,280 | 12 | 4 | 12 |
| 1,278 | 2,458/2,556 | 2,421/2,556 | 12 | 4 | 12 |

Infer and Known also matched the original width on every cue from the
256 checkpoint onward. At the end Blind matched both effect and width
on three cues. Infer never selected a single call after 64 trials.
The early advantage at 256 and final transfer advantage over Blind
passed on both seeds.

We froze the winner g for each cue. The standard test uses g before C
in isolation, then inside guC and wgC with two earlier frozen calls.
The longer contexts give 384 answers per correct cue. A donor swap
replaces the intermediate result of the first internal step with its
counterpart from another tile.

| Standard test | Infer | Blind | Known | Total |
|---|---:|---:|---:|---:|
| Isolated | 2,304 | 768 | 2,304 | 2,304 |
| Longer contexts | 4,608 | 1,536 | 4,608 | 4,608 |
| Longer half turns | 1,536 | 1,152 | 1,536 | 1,536 |
| Intermediate boards | 6,912 | 2,304 | 6,912 | 6,912 |
| Intended answers after swaps | 6,912 | 2,304 | 6,912 | 6,912 |

**Using the parser at test time.** The standard test starts with an
already selected operation. In a separate test, each frozen parser
split 192 new action draws per seed, 32 per case. We supplied the
start index and width in calls for each cue after parsing. The learner
had to replace those calls in its own split with its winning operation
and produce the same button as the simulator. A missing interval fails.
A wrong split may still yield the right button.

| Moves / calls | Infer | Blind | Known | Total |
|---|---:|---:|---:|---:|
| 14 / 5 | 384 | 60 | 384 | 384 |
| 14 / 6 | 384 | 45 | 384 | 384 |
| 14 / 7 | 384 | 59 | 384 | 384 |
| 15 / 5 | 384 | 78 | 384 | 384 |
| 15 / 6 | 374 | 54 | 384 | 384 |
| 15 / 7 | 384 | 53 | 384 | 384 |
| **All substitutions** | **2,294** | **349** | **2,304** | **2,304** |

Infer led on both seeds (1,152 and 1,142 versus 165 and 184).
Of the 384 draws, 214 appeared in training on the same seed. On those,
Infer got 1,284/1,284 answers versus 201 for Blind. The other 170 draws
covered 86 and 78 distinct strings on the two seeds. Infer got **168/170
exact splits and 1,010/1,020 answers** versus 148 correct answers for
Blind. Known got every answer. These are related measurements on 384
test layouts, six cues and just three distinct target operations.

## Did the order of the moves matter?

A retrospective check found a strong shortcut. Each original pair
contains one B, while each triple has zero or one. Even with length
balanced, letter totals can suggest a count. We grouped frozen probes
by length and number of Bs within each seed, then credited the most
common true count in every group using the answer key. This gives an
upper bound for a fixed deterministic rule using only those totals
on this sample. No model received this information.

| Frozen count decisions | Best using totals alone | Infer |
|---|---:|---:|
| All draws | 338/384 | 382/384 |
| Draws absent from training | 158/170 | 168/170 |

The parser exceeded this bound on each seed. Order helped on these
strings, though the difference on unfamiliar draws is just ten counts.

**Two errors explain every missed substitution.** See seed 1, probes
138 and 171 in section 6 of the viewer. Both are unseen 15-move strings.
The parser read `BA BA AB` as `BAB AAB`, yielding five pieces instead of
six. Three of the twelve requested intervals were missing, seven more
gave wrong buttons and two worked. On probe 138, five pieces received
51.55% probability and six received 39.31%. The strongest individual
product was in the six-piece case, but that count averages over 20
length patterns while five triples allow only one. This explains the
decision under the specified prior. It leaves the performance of
alternative priors open.

## Checks, limits and next test

The search visited 57,510 legal edges per pass per seed and arm.
Each scorer made 35,784 compositions including identity padding and
429,408 row updates. Padding never contributed to a score. Real windows
numbered 27,266 / 27,479 for Infer, 27,096 / 27,341 for Blind and
27,264 / 27,264 for Known. Bookkeeping and running time can differ.

Use `make test verify` here with the existing archive, or
`make run verify OUT=/tmp/c44-fresh` with a fresh output path and
`~/data/research/column/exp_00043/001_count/` present. CPU Python 3.12.3
and NumPy 2.4.2. All 23 focused tests passed. C43 reproduced exactly
after the shared checkpoint change. A repeat of C44 matched both JSON
files, viewer and checksums byte for byte. The [independent audit](../dev/verify_variable_count.py)
regenerated the trials and success bits, enumerated all legal splits,
and checked 7,668 training choices, 1,152 frozen parses, 144 rankings,
budgets and all probes. Chromium checked all trials and substitutions
plus 576 control combinations at each of three widths. The closed exam
remained sealed.

**Next proposal.** Keep the parser frozen. Pair strings unseen in
training that have identical numbers of As and Bs but different group
counts. Compare five versus six groups at length 14 and six versus
seven at length 15 wherever both counts have support. Balance the
pairs and report coverage before accuracy. This removes the remaining
letter-frequency shortcut. The original four spellings are still
prefix-free, trial edges are supplied, and the substitution test gives
the location and width. Discovery under those additional uncertainties
requires separate tests.
