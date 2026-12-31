# F576 · Learn when a second passage will help

[Plan](../tasks/00564-recsa-secondvalue.md) · [Checks](../tasks/00564-recsa-secondvalue.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00576/001_secondvalue/verified.json)
· [Training data and fits](/home/user/data/research/llm-fundamentals/exp_00576/001_secondvalue/training.npz)
· [Test traces](/home/user/data/research/llm-fundamentals/exp_00576/001_secondvalue/evaluation.npz)
· [Runner](../dev/recsa_secondvalue.py) · [Reader](../dev/recsa_secondvalue_read.py)
· [Ridge fits](../dev/recsa_secondvalue_model.py) · [Statistics](../dev/recsa_secondvalue_stats.py)
· [CPU audit](../dev/audit576.py) · Source `d7e6b2f3` · `exp/00576`

**Negative against the 95% target.** Learning which requests
deserve the second passage did improve on random assignment.
At 32 second reads per 64 prompts, Visible kept **93.32%**
of the full reader's prediction gain. A random half would keep
89.89% in expectation. The improvement was **.000847 bits per
subword** [.000444, .001245]. All selective rules saved 20.02%
of hidden positions and 18.18% of output projections.

The first passage's visible predictions may have helped. Adding
them to the ranking features improved savings by .000352 bits per
subword, with an interval from −.000174 to .000969. These data
cannot separate the effect from sampling variation.

Predicting whether the second passage was the actual source
worked about as well as learning its future benefit. This simpler
label kept **93.38%** and increased the number of harmed missing
continuations by 61. That was just inside our two-point limit.
Visible added 69, outside the limit.

## Same reading quota, different evidence

Each story has a stored 128-subword passage, a gap of 96,
a visible prompt of 96 and 32 future targets. Two banks each
hold 49,152 passages. Each question appears once with its source
and once without it. Changing banks also changes distractors.
The reader gets the resumption time and earlier true answers.

Training and evaluation each used 3,072 paired stories. The
gate fit uses [F478](../00478-subword-lexbank/README.md) and the
RareKeys shortlists reranked by [Found](../00548-recsa-admitted/README.md).
Evaluation uses [F542](../00542-recsa-calibration/README.md) with
[F555](../00555-recsa-blendlist/README.md)'s Mix lists. Both ask
Found for two of 16. The panel and search therefore change together.
We confirmed zero overlap in canonical documents (50,944 per panel),
128-subword records (50,688) and visible prompts (3,072). Both
panels were previously studied. No exam data were used.

**First** uses the recent prompt and the highest-ranked passage.
**Both** adds the second. The [F546](../00546-recsa-sharedprice/README.md)
reader fits weights from visible words and updates after each new
answer. When there is only one passage, duplicate the evidence
to run the frozen comparator, then remove the duplicate's share
before predicting. Forecast prices from First and Both on the
training panel give the value label, mean bits saved by adding
the second passage to the same prompt over the next 32 predictions.

For each other policy, read the second passage on 32 of 64
simultaneous questions. Give earlier questions priority on ties.
All scores use only information available before the first target.

* **Rank** predicts the value label from both leading Found
  scores, their gap, their softmax weights among all 16 and the
  two key cosines.
* **Visible** adds the first passage's mean and highest costs
  on the 96 visible words. It also gets gains over the prompt
  alone on the last 64 words, using mean, maximum, minimum
  and means over each half. The final feature is its initial
  one-passage mixture weight.
* **Address** uses the same 15 inputs as Visible and predicts
  whether the second passage is the true source.
* **Score** favors higher second scores. **Weak** favors lower
  first-passage gains on the last 64 visible words. **Half**
  favors narrower gaps. **Random** uses the same within-group
  random assignments as [F573](../00573-recsa-selectread/README.md).

Fit each regression once. Standardize features on the fitting
panel, clip to ±5 and include linear terms and all quadratic
products. Standardize again. Minimize mean squared error with
a .1 penalty on squared weights and an unpenalized intercept.
All underlying neural models remained frozen.

## Prediction quality

Training on F478 supplied **134** cases with the true source in
second place. Across all 6,144 training requests, paying for Both
instead of First saved .004509 bits per target on average.

In evaluation, savings are in bits per predicted subword relative
to the recent prompt alone at 2.413565. Balanced gives equal weight
to the two conditions. Harmed counts missing continuations costlier
than the prompt alone, out of 3,072. The source ranked first on
1,133 trials. Hits counts second-place sources actually read, out
of another 186. Present calls count second reads in the present
condition. For every selective rule the other calls of its 3,072
go to missing trials.

| Policy | Present | Missing | Balanced | Retained | Harmed | Hits | Present calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Both | 0.044610 | 0.004770 | 0.024690 | 100.00% | 2066 | 186 | 3072 |
| First | 0.036372 | 0.003019 | 0.019696 | 79.77% | 2227 | 0 | 0 |
| Random | 0.039955 | 0.004252 | 0.022103 | 89.52% | 2131 | 98 | 1533 |
| Half | 0.040263 | 0.004246 | 0.022255 | 90.14% | 2134 | 113 | 1288 |
| Weak | 0.040807 | 0.004350 | 0.022579 | 91.45% | 2122 | 109 | 1188 |
| Score | 0.041409 | 0.003797 | 0.022603 | 91.55% | 2153 | 138 | 1636 |
| Address | 0.042088 | 0.004023 | 0.023055 | 93.38% | 2127 | 142 | 1408 |
| Rank | 0.041658 | 0.003718 | 0.022688 | 91.89% | 2146 | 131 | 1661 |
| Visible | 0.042247 | 0.003833 | 0.023040 | 93.32% | 2135 | 128 | 1477 |

## What contributed

The expected random baseline is .022193, the average of First
and Both across all stories. Random in the previous table is one
realization. Compare gains over the expectation, over the realized
assignment and for Visible over each competing assignment. Brackets
are 95% bootstrap intervals with 5,000 paired draws using seed 5491.
Sample the 12 complete 128-story streams per shard with replacement.
Keep the fits, banks and simultaneous groups fixed.

| Policy | Over expected random | Over realized random | Visible minus policy |
|---|---:|---:|---:|
| Half | 0.000062 [-0.000488, 0.000607] | 0.000151 [-0.000617, 0.000907] | 0.000785 [0.000157, 0.001432] |
| Weak | 0.000386 [-0.000114, 0.000894] | 0.000475 [-0.000180, 0.001154] | 0.000461 [-0.000106, 0.001022] |
| Score | 0.000410 [-0.000098, 0.000883] | 0.000499 [-0.000050, 0.001066] | 0.000437 [-0.000276, 0.001162] |
| Address | 0.000862 [0.000476, 0.001270] | 0.000952 [0.000426, 0.001503] | -0.000015 [-0.000488, 0.000475] |
| Rank | 0.000495 [0.000049, 0.000875] | 0.000585 [0.000149, 0.001032] | 0.000352 [-0.000174, 0.000969] |
| Visible | 0.000847 [0.000444, 0.001245] | 0.000937 [0.000429, 0.001428] | — |

Visible beat both random baselines and the original smallest-gap
Half. Its advantage over Rank was **inconclusive**. Address and
Visible were close despite different objectives. Neither simple
rule showed a clear advantage over expected random allocation.

## Safety and decisions

Require at least 95% of Both's balanced savings and positive lower
bounds on the margin above 90% and the advantage over expected
random. Allow at most .001 extra missing bits per target with
upper bound below .002 and no more than two percentage points
more missing continuations harmed. Compare with Both.

| Policy | Margin over 90% | Extra missing cost | Additional harmed, percentage points |
|---|---:|---:|---:|
| Half | 0.000034 [-0.000608, 0.000634] | 0.000523 [0.000087, 0.000970] | 2.21 |
| Weak | 0.000358 [-0.000172, 0.000892] | 0.000420 [-0.000021, 0.000909] | 1.82 |
| Score | 0.000382 [-0.000321, 0.001055] | 0.000973 [0.000380, 0.001592] | 2.83 |
| Address | 0.000834 [0.000355, 0.001277] | 0.000747 [0.000084, 0.001461] | 1.99 |
| Rank | 0.000467 [-0.000158, 0.001021] | 0.001052 [0.000463, 0.001737] | 2.60 |
| Visible | 0.000819 [0.000493, 0.001181] | 0.000937 [0.000352, 0.001592] | 2.25 |

All six rules missed the 95% requirement. Address came closest
and met the other thresholds. Visible also missed the harm limit.
The intervals condition on these fitted models. The extra
comparisons are descriptive and have no multiple-test adjustment.

## What the gates cost

At evaluation each arm physically ran Recent and the first read
on every row. All selective arms also ran 3,072 second reads in
96 exact batches of 32, with no padding. Both required 3,913,728
hidden rows and 2,162,688 vocabulary projections. Selective arms
required 3,130,368 and 1,769,472, saving **20.02% and 18.18%**.
First required 2,347,008 and 1,376,256 respectively.

Rank uses seven inputs, 28 product features and a linear map
with 36 coefficients including its intercept. Visible and Address
each take 15 inputs, form 120 products and fit 136 coefficients.
All selective rules compare 64 scores per group or use a random
permutation. The simple rules require no fit. Visible and Address
also calculate the initial one-passage comparator for all requests
before choosing. They invoke the two-passage comparator on the
selected half. Rank, Score, Weak, Half and Random calculate just
one comparator per request after selection. None of these choices
reduces search or ranking. We measured reader positions and
projections. We have no latency comparison or end-to-end speedup.

## Checks and reproduction

Preflight verified Both on 64 questions per bank and panel, and
First on the two evaluation banks. Changing future targets and
the unread passage left the visible gate's inputs and choices
unchanged with ranking metadata held fixed. Permuting the raw
ranking scores changed the control selections. Real meter counts
matched the 32 selected rows. Regression, tie order, budgets and
decision boundaries passed deterministic tests.

The [first run](/home/user/data/research/llm-fundamentals/exp_00576/attempt1/run.log)
at `d2347a05` completed its forecasts, then the report asked for
F573's absent Gap arm. We corrected the accounting and added a
complete synthetic comparison to the tests. The
[repeated checks](/home/user/data/research/llm-fundamentals/exp_00576/requalified.json)
used identical thresholds and observations. Only the two code
hashes changed in the setup.
The [training and evaluation traces](/home/user/data/research/llm-fundamentals/exp_00576/identity.log)
matched the original attempt byte for byte. A fresh process repeated
the fits, gates and forecasts. Every issued price matched the
corresponding First or Both forecast exactly. Independent CPU
checks reconstructed the labels, visible features, priors and
cumulative likelihoods. They fit the same regressions by augmented
least squares, recovered all schedules and verified paired effects,
work and decisions. Both development suites passed.

Use the [Makefile](Makefile) with pinned archives under `DATA`,
a fresh `OUT` and an RTX 4090. Run `make test preflight`, check
admission, then `make run verify`.

Keep both readings when quality is the priority. If a half quota
is required, compare the frozen Address and Visible rules on fresh
prompts. Also check whether the fallback to a single passage
needs its own initial mixture calibration. Transferring a gate
and a reader together can change both the selected cases and
the losses when the runner-up is skipped.
