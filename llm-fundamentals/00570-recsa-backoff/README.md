# F570 · What does a phrase add to word frequencies?

**Both full streams passed · Neither whole-word subset passed** · [Plan](../tasks/00558-recsa-backoff.md) · [Checks](../tasks/00558-recsa-backoff.json)

Add historical frequencies, one-ID transitions and phrase
continuations in turn. Separate speaker labels and word pieces.

[Runner](../dev/recsa_backoff.py) · [Counts and prices](../dev/recsa_backoff_data.py)
· [Scoring](../dev/recsa_backoff_score.py) · [Tests](../dev/test_recsa_backoff.py)
· [Independent checks](../dev/audit570.py) · Source `ab3575bf` · Tag `exp/00570`

**Speaker lines account for 83.6% of extra phrase savings on the
plays.** Given frequencies and one-token transitions, remembering
longer phrases made whole words outside those lines harder to
predict. The large savings on the weak reader from
[F569](../00569-recsa-echo/README.md) need this control.

| Bits per subword, lower is better | 1,048,576 TinyStories | 360,448 play tokens |
|---|---:|---:|
| Frozen Local512 | 2.061463 | 9.97432 |
| + rolling frequencies | 2.061463 | 8.43902 |
| + one-ID transitions | 2.059858 | 6.90018 |
| + longer phrase votes | **2.058798** | **6.53163** |
| Replace votes by displaced values | 2.059859 | 6.90018 |
| F569 longer phrases alone on Local512 | 2.059536 | 8.06276 |
| Smoothed counts without neural model | 6.605486 | 7.15068 |
| Counts plus longer phrases | 6.433870 | 6.89837 |
| Bayesian mixture of the two full paths | 2.058799 | 6.53163 |

Each + retains previous stages. The 16,384-ID memory moves one
step after each forecast. Per-stage copy weights depend only on
prior outcomes. Through the first-order control we save 3.07414
of 3.44269 bits on the plays. The additional phrase gain is
.36855 [.33450, .40333] there, and .001060 [.000827, .001313]
in stories. Displacing the last stage gave similar differences.

| Additional play bits saved over one-ID transitions | IDs | Total saved |
|---|---:|---:|
| Lines ending in a colon | 73,503 | 111,050 |
| Other lines, no letters | 68,406 | 13,258 |
| Other lines, whole words | 86,605 | **−7,771** |
| Other lines, remaining pieces | 131,934 | 16,307 |

Whole words lost .08973 [.08046, .09998] per ID on the plays.
TinyStories gained .000878 [.000628, .001142] on its 709,134
whole-word IDs, below .001. A whole word here has at least
three ASCII letters, fits in one ID with an optional leading
space and touches no adjacent letters. Colon lines can include
non-speakers. Both labels are for scoring alone. There is no
test of comprehension here.

With a fresh OUT use the [Makefile](Makefile) to run
`make test preflight`, inspect, then `make run verify`.
Sources and prices match F567 and F569. A fresh process
reproduced the result. A separate audit checked counts,
labels, probabilities, bounds, intervals and decisions.
Both development suites passed. Intervals use 5,000 circular
block draws of 32,768 tokens over realized prices. They do
not restart the posterior inside a sample. These are reused
open streams.
