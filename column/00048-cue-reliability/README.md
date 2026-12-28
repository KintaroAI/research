# c/00048 · When should the learner trust the order?

**Complete · 2026-12-27** · Source `c/00048` (`ed88a237`) · [Plan](../tasks/00039-cue-reliability.md) · [Estimator](../dev/cue_reliability.py) · [Feedback source](../dev/ambiguous_context.py) · [Reproduce](Makefile)

**The learner recognized an unhelpful cue with familiar examples.
It struggled to transfer that judgment to new patterns.** With all
practice, confidence on neutral cues was 50.07% and 51.05%, close to
the true 50%. When we withheld the whole family of neutral examples,
confidence rose to 60.63% and 57.73%. Seed 0 passed the planned test.
Seed 1 lost to a fixed 75% forecast and missed the threshold for
informative cues. The evidence for adoption is inconclusive.

[Interactive comparison](/home/user/data/research/column/exp_00048/001_reliability/comparison.html) · [Coverage](/home/user/data/research/column/exp_00048/coverage.log) · [Scores](/home/user/data/research/column/exp_00048/001_reliability/summary.json) · [Forecasts and fitted weights](/home/user/data/research/column/exp_00048/001_reliability/evidence.json) · [Audit](/home/user/data/research/column/exp_00048/verify.log)

## The question

[C47](../00047-ambiguous-context/README.md) let the same moves have
two legal readings. The order of two earlier events, XY or YX, helped
predict which reading the simulator used. Yet the selector flipped
its choice even when the order gave no information. C48 asks how
much confidence the learner should put in each choice.

When the readings differ in the number of `BAB` groups, XY favors
the reading with more on seed 0 and fewer on seed 1. YX reverses
the preference. The favored reading has probability 75%. When the
counts agree, both readings have probability 50%. Only the evaluator
knows this rule. The learner gets the five-word dictionary, observed
order and moves.

The viewer opens on seed 1, string 7, `AAAAAABABAAABAB`. The
readings are `AAA AAA BA BA AAB AB` and `AAA AAA BAB AAA BAB`.
After XY the second has a 25% chance. The learner assigned it
**56.84%** when related examples were excluded and **32.49%** with
all practice. Switch the practice setting to see the direction change.

## What information was available

We reused C47's logs for 429 shorter strings per seed. Each contains
14 moves. We rebuilt the two possible readings from the raw moves,
then used the frozen [C44](../00044-variable-count/README.md) Infer
operations after 1,278 trials to compute both possible edited boards.
When the maps agree, the logged match bit tells us nothing about the
intended reading. We skipped that update. When the maps differ, the
random choice and its success bit identify which reading worked.
This left **273 and 269 usable observations**. All fitted methods had
the same feedback. The learner received no hidden readings, simulator
rates or previously fitted C47 selector.

For each pair we subtracted the first reading's word counts from
the second's, in the order `AB BA AAA AAB BAB`. A family includes
all proportional differences and their reversals. For the **primary
test** we fitted a new model for each of seven test families after
excluding every practice member of that family. Each of the 839
longer strings contributed once per method per seed. Fits share
practice examples. The **full-practice diagnostic** used all shorter
strings, allowing familiar differences as in C47.

## How confidence was learned

The learner averaged six explanations with equal initial weight.
Five each propose a different word. For that word, XY favors the
reading with more occurrences at an unknown rate. YX reverses the
direction. The rate can be below half, so either association is
possible. Equal counts imply even odds. The sixth explanation always
gives even odds. This design assumes that a single word might carry
the signal and that the two orders act symmetrically.

For a word with `a` supporting votes and `b` opposing votes, the
predictive rate is `(a+1)/(a+b+2)` under a uniform Beta prior.
We weighted the explanations by the likelihood of the observed
sequence integrated over that rate. Each equal-count observation
contributes a factor of one half. Reversing the presentation of the
readings complemented the probability of the second reading.

We compared three controls. **Even** assigns 50% to each reading.
**Fixed** learns which reading in the canonical length ordering
usually wins after XY and assigns it 75%. **Pooled** learns the rate
of that same preference from all usable votes with a uniform prior.
Both reverse their preference for YX. They exploit C47's ordering
shortcut. We also report the simulator's true probabilities as a
reference.

## Probability scores

We committed probabilities before seeing the requested edit. On
9,404 requests both readings had identical effects, so either passed.
We scored the other 12,685 requests, including 9,176 with informative
cues and 3,509 with neutral cues. The Brier score averages squared
error between the forecast probability of reading 2 and its actual
zero-or-one outcome. Lower is better. We integrated the same eight
equally likely cases per request as C47. With true probability `q`
and estimate `p`, the expected score is `q(1-q) + (p-q)²`. Only the
second term can be reduced. Multiple edits share each decision.

| Practice | Seed | Learned | Fixed 75% | Pooled | Even | Simulator |
|---|---:|---:|---:|---:|---:|---:|
| Exclude family | 0 | **0.22016** | 0.22208 | 0.24806 | 0.25000 | 0.20479 |
| Exclude family | 1 | 0.22960 | **0.22208** | 0.23330 | 0.25000 | 0.20479 |
| All shorter strings | 0 | **0.20511** | 0.22208 | 0.21781 | 0.25000 | 0.20479 |
| All shorter strings | 1 | **0.20823** | 0.22208 | 0.21828 | 0.25000 | 0.20479 |

For informative cues we report the probability assigned to the
reading favored by the simulator, even if the learner prefers the
other one. For neutral cues we report the larger of the two assigned
probabilities. The final column scores the learner's more likely
reading as a single choice on conflicting edits.

| Practice | Seed | Informative, target 75% | Neutral, target 50% | Informative Brier | Neutral Brier | Choice accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Exclude family | 0 | 62.64% | 60.63% | 0.20444 | 0.26129 | 68.08% |
| Exclude family | 1 | 57.83% | 57.73% | 0.21952 | 0.25597 | 65.49% |
| All shorter strings | 0 | 72.91% | 50.07% | 0.18794 | 0.25000 | 68.08% |
| All shorter strings | 1 | 68.14% | 51.05% | 0.19221 | 0.25011 | 68.08% |

We required a lower primary score than all controls on each seed,
with informative and neutral values on opposite sides of 62.5%.
Seed 0 barely cleared the informative threshold. Seed 1 passed only
the neutral check. Weighting the seven families equally also split
the verdict. Learned scored 0.20169 and 0.21961 versus 0.20536 for
Fixed, 0.21691 and 0.21310 for Pooled and 0.25000 for Even.

## Why the exclusion mattered

Each row shows the practice bits retained after excluding one family
and the resulting Brier score on that family's longer strings. The
family identifier gives the smallest integer difference with its
first nonzero entry positive.

| Difference | Test strings | Conflicts | Usable bits, seeds 0 / 1 | Brier, seed 0 | Brier, seed 1 |
|---|---:|---:|---:|---:|---:|
| `0,0,1,-2,1` | 1 | 25 | 273 / 269 | 0.18796 | 0.19484 |
| `0,3,0,-1,-1` | 8 | 188 | 266 / 263 | 0.18797 | 0.19372 |
| `1,-1,0,0,0` | 389 | 3,509 | 205 / 205 | 0.26129 | 0.25597 |
| `1,-1,1,-2,1` | 32 | 813 | 266 / 262 | 0.18881 | 0.19366 |
| `1,2,-1,1,-2` | 32 | 659 | 256 / 253 | 0.18983 | 0.28890 |
| `1,2,0,-1,-1` | 376 | 7,469 | 101 / 95 | 0.20794 | 0.21702 |
| `2,-2,1,-2,1` | 1 | 22 | 273 / 269 | 0.18799 | 0.19316 |

**Two explanations become indistinguishable.** All 389 neutral
strings share one family. After excluding it, every one of the 205
usable examples on each seed had fewer `BA` and more `BAB` groups
in reading 2. A rule favoring more `BAB` and a rule favoring fewer
`BA` therefore made identical predictions on this evidence. Their
posterior weights were equal, 48.73% each on seed 0 and 46.67% each
on seed 1. Yet on a neutral string `BAB` counts tie and `BA` counts
differ. With all practice the `BAB` hypothesis received 99.59% and
90.40% of the weight.

**One informative family reversed the choice.** On seed 1 the family
containing string 7 gave the `AAB` explanation 67.20% of the weight
and `BAB` 30.26%. The learner favored the less likely reading on its
659 conflicts. The largest informative family also lost 210 practice
examples under exclusion and supplied 7,469 of 12,685 scored requests.
The exclusions change both the variety and quantity of evidence,
so the score gap alone cannot separate those effects.

## Verification and next test

Run `make test verify` here against the archive, or
`make run verify OUT=/tmp/c48-fresh` with a new directory and
the C44 and C47 archives under `~/data/research/column/`. CPU Python
3.12.3. All 11 focused tests passed. The [independent verifier](../dev/verify_cue_reliability.py)
regenerated the practice draws and board maps, reconstructed the
usable bits, multiplied successive predictive probabilities and
scored the eight cases explicitly. A [repeat](/home/user/data/research/column/exp_00048/repeat.log)
matched the JSON files, viewer and checksums byte for byte. The
[browser checks](/home/user/data/research/column/exp_00048/browser.log)
covered three screen widths and 6,712 forecasts. No new experience
was collected. The closed exam remained sealed.

**Next proposal.** Give the learner a small fixed budget of shorter
examples. Compare selecting edits where highly weighted explanations
disagree with random selection from the same pool. Match the number
of feedback bits and charge for inspecting candidates. Test both
on the same longer strings. Keep track of which patterns enter
practice and report previously unseen ones separately.
