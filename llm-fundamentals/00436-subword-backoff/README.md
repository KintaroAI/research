# F436 · When to trust a passage and when to keep both predictions

**Strict, Fixed and Soft all passed both indexes on replay.**
[Plan](../tasks/00424-subword-backoff.md)
· [Checks](../tasks/00424-subword-backoff.json)
· [Replay](../dev/subword_backoff.py) · [Scoring](../dev/backoff_probe.py)
· [Original update](../dev/hedge_probe.py) · [Tests](../dev/test_subword_backoff.py)
· [Audit](../dev/audit436.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00436/001_backoff/verified.json)

**A stricter cutoff kept about 94.5% of the benefit at lower reader
cost. Keeping both predictions and updating their weights retained
essentially all the benefit and capped the worst loss at two bits
per question.** The tradeoff is how often a wrong memory causes
harm. With no relevant record, Strict hurt just 4 to 6 answers out
of 2,048. Soft hurt over 1,700 by small amounts, offset on average
by larger wins on the remainder.

## The earlier comparison stays fixed

Use [F430](../00430-subword-trust/README.md)'s verified costs for
2,048 TinyStories questions. A bank of 1,024 earlier passages holds
one root per story, half from F354 Split and half from F396 Practice.
F411 Pair decoded the roots. Use either the eight lexical suggestions
or the first six plus two from current learned keys. F258 priced the
32 observed subwords given each 64-subword suggestion. Keep the best
candidate and its lead in bits over second place. Each question runs
with and without its source, using two different banks. As in F430,
we predict the following 32 subwords using earlier true answers.

For each index keep the original threshold from a separate pair
of calibration banks. A gap must strictly exceed the threshold.
**Hard** uses the winner only when the observed lead is above the
103rd highest among 2,048 calibration cases lacking their sources.
It otherwise uses **Recent**, which sees just the observed text.
**Strict** requires beating the 21st highest, allowing at most
20 calibration errors instead of 102.

| Index | Hard threshold | Strict threshold |
|---|---:|---:|
| Lexical | 24.38601 | 34.59883 |
| Mixed | 23.18889 | 35.67056 |

**Fixed** and **Soft** keep the Hard threshold. On acceptance give
the winner 75% of the probability weight. Otherwise give it 6.25%.
The remaining share goes to Recent. Fixed keeps these weights.
Soft multiplies each weight by the probability its view gave the
word that just arrived, then normalizes before predicting again.
Reset on every question. This repeats [F392](../00392-subword-donor/README.md)
under a different retrieval task. It needs only the two readers'
probabilities on each true word.

## Benefit versus harm

Savings are bits per predicted subword relative to Recent alone.
Keep is the percentage of Hard's savings retained on present trials.
Negative savings mean extra cost. Missing trials have no true source.

| Index | Rule | Present savings | Keep | Missing savings |
|---|---|---:|---:|---:|
| Lexical | Hard | +0.16069 | 100% | −0.00686 |
| Lexical | Strict | +0.15196 | 94.57% | −0.00014 |
| Lexical | Fixed | +0.15790 | 98.26% | +0.00211 |
| Lexical | Soft | +0.16062 | 99.96% | +0.00062 |
| Mixed | Hard | +0.15710 | 100% | −0.00685 |
| Mixed | Strict | +0.14847 | 94.50% | −0.00005 |
| Mixed | Fixed | +0.15599 | 99.29% | +0.00238 |
| Mixed | Soft | +0.15924 | 101.36% | +0.00119 |

On missing trials, **gross harm** counts only losses, giving zero
to improvements before averaging over all trials. It is in bits per
subword. Counts and maxima use the full 32-subword prediction.

| Index | Rule | Gross harm | Questions hurt | Over 2 bits lost | Worst loss in bits |
|---|---|---:|---:|---:|---:|
| Lexical | Hard | 0.00738 | 62 | 55 | 38.042 |
| Lexical | Strict | 0.00031 | 6 | 3 | 6.192 |
| Lexical | Fixed | 0.00611 | 908 | 44 | 15.895 |
| Lexical | Soft | 0.00384 | 1,727 | 0 | 2.000 |
| Mixed | Hard | 0.00791 | 68 | 57 | 22.204 |
| Mixed | Strict | 0.00028 | 4 | 3 | 6.655 |
| Mixed | Fixed | 0.00621 | 914 | 42 | 12.042 |
| Mixed | Soft | 0.00394 | 1,734 | 0 | 2.000 |

Soft assigns the observed sequence a weighted sum of its two
likelihoods under Recent and the chosen passage. The weights here
are the **initial** ones, since the updates account for revealed
words. At least one quarter of Recent's sequence probability always
survives. This caps the excess at two bits on accepted trials and
0.09311 bits on declines where Recent keeps 15/16. The bound covers
the same sequence scored by both views. It does not cover acting on
sampled predictions and changing what happens next.

## All three met the point and interval requirements

These are the adverse ends of the paired 95% percentile intervals in
bits per subword. The present column must be at least zero. The next
two require at most 0.005 and strictly above zero respectively.

| Index | Rule | Min present savings above 90% of Hard | Max missing cost vs Recent | Min missing gain vs Hard |
|---|---|---:|---:|---:|
| Lexical | Strict | 0.00408 | +0.00050 | 0.00452 |
| Lexical | Fixed | 0.01191 | −0.00078 | 0.00752 |
| Lexical | Soft | 0.01431 | +0.00038 | 0.00548 |
| Mixed | Strict | 0.00347 | +0.00047 | 0.00461 |
| Mixed | Fixed | 0.01298 | −0.00099 | 0.00772 |
| Mixed | Soft | 0.01571 | −0.00007 | 0.00602 |

Updating the weights changed the balance even against the identical
starting mix. With the source present Soft saved an additional
0.00272 [0.00120, 0.00427] for Lexical and 0.00325 [0.00155, 0.00503]
for Mixed over Fixed. With it missing Soft cost 0.00149 extra
[0.00036, 0.00260] and 0.00120 [0.00011, 0.00222]. The 5,000 paired
bootstrap draws used seed 4361 and kept conditions together within
bank and date. These intervals condition on the readers, banks and
thresholds. The same stories motivated the comparison.

## What changed inside each view?

Each cell lists present and missing trials in that order. Date
columns give savings by source writer in bits per subword. For
missing records use the date of the excluded source. Weight is the
average share of the selected passage at the first and last target.

| Index | Rule | Split | Practice | First weight | Last weight |
|---|---|---|---|---|---|
| Lexical | Hard | .15561 / −.00802 | .16576 / −.00569 | .6113 / .0381 | unchanged |
| Lexical | Strict | .14624 / −.00028 | .15768 / .00000 | .5562 / .0054 | unchanged |
| Lexical | Fixed | .15221 / .00209 | .16358 / .00213 | .4828 / .0887 | unchanged |
| Lexical | Soft | .15548 / −.00009 | .16575 / .00134 | .4828 / .0887 | .5828 / .0673 |
| Mixed | Hard | .14914 / −.00780 | .16506 / −.00591 | .6064 / .0435 | unchanged |
| Mixed | Strict | .14206 / −.00015 | .15488 / .00004 | .5425 / .0039 | unchanged |
| Mixed | Fixed | .14947 / .00242 | .16251 / .00235 | .4794 / .0924 | unchanged |
| Mixed | Soft | .15347 / .00070 | .16501 / .00167 | .4794 / .0924 | .5760 / .0698 |

## Cost and checks

Every list prices eight candidates for 95 reader positions each.
Recent requires 63 extra positions. Using the selected passage
requires 127. Charge both for Fixed and Soft on **every question**,
950 positions total. Mixed pays for two index scans. These counts
exclude indexing, query encoding, decoding, padding and arithmetic.

| Index | Rule | Acceptances present / missing | Mean positions present / missing |
|---|---|---:|---:|
| Lexical | Hard | 1,252 / 78 | 862.1 / 825.4 |
| Lexical | Strict | 1,139 / 11 | 858.6 / 823.3 |
| Mixed | Hard | 1,242 / 89 | 861.8 / 825.8 |
| Mixed | Strict | 1,111 / 8 | 857.7 / 823.3 |

Five tests and six setup groups passed. Checked F430's eight bank
and date groups, rebuilt 12,288 lists, winners and margins, and
recovered all four original Hard scores exactly. Both present
savings exceeded 0.10 and both missing costs exceeded 0.005.
Perturbing current and later evidence kept the current weight
unchanged. Checked normalization, reset, ties, loss bounds, work
and decision boundaries. Fresh replay matched arrays and results.
An independent prefix likelihood calculation reproduced all
trajectories, 38 intervals and the decisions on CPU.
No training, model forward passes or closed data.

Keep Strict for tests that value low reader work and infrequent
harm. Keep Soft for tests that prioritize a bound on individual
losses. Confirm all rules on previously unused stories with the
thresholds frozen before choosing.

Run source `45f789b9` with F430 and the [Makefile](Makefile).

```sh
export OUT=$(mktemp -d)
make test preflight
# Check setup.json and record admission.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
