# F576 · Learn when a second passage will help

[F573](../00573-recsa-selectread/README.md) saw no clear advantage
from giving second readings to the closest contests. It retained
90.14% of the savings at half of the second calls. Test whether
a learned rule can use the first passage's performance on already
visible words to predict how much a second read adds.

## Separate fit and evaluation

Use [F478](../00478-subword-lexbank/README.md)'s open stories as
**training data for this gate**. Recover the actual RareKeys Found
rankings and full Shared forecasts from F548, F551 and F557.
Recreate First and Both using F573's frozen readers on these
3,072 paired stories. Fit only on the resulting 6,144 rows.
Use [F542](../00542-recsa-calibration/README.md)'s distinct 3,072
story pairs and F573's Mix retrieval for evaluation. Require
disjoint canonical documents and exact 128-subword records and
96-subword questions across fit and evaluation. Do not tune on
the evaluation panel. Search changes on transfer. Both panels
have been studied before. No closed exam.

Each question has 96 visible subwords and 32 future targets.
Train a ridge regression on the reduction in mean target cost
from opening the second passage, First minus Both in bits per
target. Give the two bank trials equal weight. Use feature means
and population standard deviations on the fit set, clip standardized
values to ±5, and use all linear and degree-two terms including
squares. Standardize these columns again. Minimize mean squared
error plus .1 times squared coefficient norm, with a free intercept.
Set constant columns to zero. One deterministic fit per objective,
no validation sweep.

* **Rank** uses both leading raw Found scores, their gap,
  both softmax probabilities among all 16 and both key cosines.
* **Visible** is primary. Add the first passage's mean and maximum
  costs on the visible 96 words, its mean gain against Recent on
  the comparable last 64, maximum and minimum individual gain there,
  means on both halves of these 64 and the F546 one-passage prior.
* **Address** uses the same inputs but fits the indicator that the
  second passage was the actual source. This label is for fitting only.
* **Score** favors the larger raw second score. **Weak** favors
  smaller gains of the first passage on the last 64 visible words.
* **Half** and **Random** repeat the original smallest-gap and
  random half policies. **Both** and **First** anchor the full
  and single reading forecasts.

Every selective arm grants second readings to the highest 32
scores in each group of 64 simultaneous requests per bank in F573
order. Break ties by earlier request. Use the F573 random schedule.
No target costs, second-passage forecasts or source labels enter
a deployed score. The frozen reader's first two passes are Recent
and the top passage. Reuse those outputs for forecasting and
selection. Compact and actually run the selected second reads.
Count all hidden rows and projections including padding with F546
meters. Charge the gate separately in features and linear map size.
Retrieval and ranking stay fixed. No timing claim.

## Decision and controls

For Visible require at least 95% of Both's balanced savings over
Recent, positive lower bound on the margin above 90%, and positive
advantage including the lower bound over exact expected random
assignment, half of each of First and Both. Require at least 15%
fewer hidden and output rows than Both, at most .001 extra missing
bits per target with upper bound below .002 and at most two points
more harmed missing continuations. Apply these tests separately
to the other nonrandom selective arms. A point miss is negative,
a bound miss alone inconclusive. Require a separate positive
lower bound versus Rank for a claim about added visible evidence.
Compare against Half, Score, Weak, Address and realized random
assignment. Report true second sources read and missing-source
behavior. Use F573's paired 5,000 bootstrap draws of whole streams
of 128 stories per shard, seed 5491, conditional on fitted rules.

Before admission recover Both on 64 prompts per bank of each
panel and First on the evaluation panel. Exercise altered answers
and unused second passages, verify working and damaged rankings,
prove score selection and regression on fixtures, and meter actual
second calls at half quota. Recompute every issued cost and decision
in a fresh process, then check training, feature availability,
predictions, work and paired comparisons independently on CPU.
