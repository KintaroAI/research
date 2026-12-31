# F580 · Calibrating a single passage under fixed reading quotas

[Plan](../tasks/00568-recsa-firstprior.md) · [Checks](../tasks/00568-recsa-firstprior.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00580/001_firstprior/verified.json)
· [Fit grid and output costs](/home/user/data/research/llm-fundamentals/exp_00580/001_firstprior/priors.npz)
· [Runner](../dev/recsa_firstprior.py) · [Fit](../dev/recsa_firstprior_model.py)
· [Statistics](../dev/recsa_firstprior_stats.py) · [Independent CPU audit](../dev/audit580.py)
· Source `650cfffc` · `exp/00580`

**Negative.** Raising the initial weight on the first passage
helped when the source was available and hurt when it was missing.
With Visible routing, the change saved .000267 bits per target on
present trials and cost .000311 on missing trials. The balanced
change was **−.000022** [−.000155, .000108]. The gate retained
**93.23%** of the full reader's prediction gain, below 95%.

With Address the balanced change was +.000072 [−.000052, .000196].
This improvement was inconclusive. Retention was 93.67%. Always one
went from 79.77% to 80.35%. Keep the original weights.

## Why each fixed policy harmed the same stories after recalibration

Take one complete continuation and call its likelihood under
recent text alone R and its likelihood with the older passage O.
For initial passage weight p, the mixture probability of the
whole continuation is (1 − p)R + pO. Subtracting R gives

```
mixture likelihood − recent likelihood = p × (O − R)
```

For any **positive** p the sign is fixed. Changing p can change
individual predictions, the magnitude of a loss and the average
log score. It cannot change which whole continuations lose to
Recent. This holds for this reader's likelihood updates and one
older passage. Requests with two older passages were unchanged.

Under Visible, the same 2,135 of 3,072 missing-source continuations
lost to Recent with every setting. The sum of the losses on those
continuations grew from 570.6 bits to 680.2 after calibration.
A rule that assigns an exact zero can turn a loss into a tie.
Changing the sequence update rule or which passages get read
would also change this analysis.

## What was held fixed

Replay [F576](../00576-recsa-secondvalue/README.md)'s saved
predictions. The two banks each hold 49,152 older 128-subword
passages. Each of 3,072 stories supplies one prompt to each bank.
Its earlier passage is present in one. Distractors also change
between the banks. After a gap of 96 subwords,
show 96 visible subwords and forecast 32. Each preceding true
answer becomes visible after prediction. Resumption time is given.

Fit using only the scores from [F478](../00478-subword-lexbank/README.md)'s
always-one path, with the RareKeys shortlist and Found ranking.
Each of 6,144 fitting requests has the forecast with the recent
text alone and the forecast with the first passage added. The
[F546](../00546-recsa-sharedprice/README.md) comparator originally
sets their relative weight using visible evidence. All calibration
rules reuse that input. F542 outcomes, second-passage outcomes
and gate decisions play no part in fitting.

For transfer use [F542](../00542-recsa-calibration/README.md)
with [Mix](../00555-recsa-blendlist/README.md). First always
reads only the winning passage. Visible, Address and Random
keep the F576 assignments of 32 second readings per group of 64.
Visible used ranking evidence and visible first-passage scores
to predict the gain from a second read. Address predicted the
identity of the second passage as the source. Random spent
the same number of calls. The gate still sees the **original**
initial weight. Every request with two passages keeps its
unchanged Both forecast.

## A two-parameter adjustment

For the original one-passage weight p, use the following
initial probability for the passage-conditioned forecast.

```
u = clip(p / 0.75, 1e-12, 1 - 1e-12)
p_new = 0.75 × sigmoid(a × logit(u) + b)
```

Give the remaining probability to the recent forecast alone.
This preserves a minimum 25% initial weight on recent evidence.
The original setting (1, 0) returns p exactly. Offset permits an
intercept only, with slope fixed at one. Constant uses zero
slope. Calibrated fits both parameters. Compare slopes from zero
to 2.5 in steps of .05 and offsets from −5 to 5 in steps of .1.
Minimize fitting cost per subword. Prefer the lowest slope,
then the lowest offset, on a tie.

Once prediction starts, each component's weight updates by the
likelihood it assigned to each revealed answer. Multiplying
those conditional mixture probabilities gives the weighted
sum of the two whole-continuation likelihoods. This lets us
score every candidate directly on the fitting set and then
replay each chosen rule one prediction at a time.

## Fitting and transfer

No input reached the numerical clipping bounds. Fitting cost
is mean bits per target over all F478 requests.

| Rule | Slope | Offset | Mean passage weight | Fitting cost |
|---|---:|---:|---:|---:|
| Original | 1.0 | 0.0 | 19.58% | 2.391402 |
| Constant | 0.0 | −0.4 | 30.10% | 2.394112 |
| Offset | 1.0 | 0.8 | 27.93% | 2.390817 |
| Calibrated | 1.4 | 1.4 | 27.73% | 2.390736 |

On F542, Recent costs 2.413565 bits per predicted subword.
Both saves .044610 with the source, .004770 without and .024690
under the equal-weight average. Harmed counts missing trials where
the 32 answers cost more than Recent. Both harmed 2,066. Weight
is the mean initial older-passage weight on requests with a
single reading. Retained divides balanced savings by Both's.

| Policy | Rule | Weight | Present | Missing | Balanced | Retained | Harmed |
|---|---|---:|---:|---:|---:|---:|---:|
| First | Original | 21.91% | 0.036372 | 0.003019 | 0.019696 | 79.77% | 2227 |
| First | Constant | 30.10% | 0.031962 | 0.001511 | 0.016737 | 67.79% | 2227 |
| First | Offset | 30.49% | 0.037253 | 0.002523 | 0.019888 | 80.55% | 2227 |
| First | Calibrated | 30.82% | 0.037405 | 0.002273 | 0.019839 | 80.35% | 2227 |
| Visible | Original | 25.45% | 0.042247 | 0.003833 | 0.023040 | 93.32% | 2135 |
| Visible | Constant | 30.10% | 0.038772 | 0.003048 | 0.020910 | 84.69% | 2135 |
| Visible | Offset | 32.71% | 0.042469 | 0.003633 | 0.023051 | 93.36% | 2135 |
| Visible | Calibrated | 32.61% | 0.042513 | 0.003523 | 0.023018 | 93.23% | 2135 |
| Address | Original | 26.73% | 0.042088 | 0.004023 | 0.023055 | 93.38% | 2127 |
| Address | Constant | 30.10% | 0.038428 | 0.003292 | 0.020860 | 84.49% | 2127 |
| Address | Offset | 34.13% | 0.042492 | 0.003794 | 0.023143 | 93.73% | 2127 |
| Address | Calibrated | 34.34% | 0.042566 | 0.003690 | 0.023128 | 93.67% | 2127 |
| Random | Original | 21.61% | 0.039955 | 0.004252 | 0.022103 | 89.52% | 2131 |
| Random | Constant | 30.10% | 0.037790 | 0.003493 | 0.020642 | 83.60% | 2131 |
| Random | Offset | 30.16% | 0.040494 | 0.003997 | 0.022246 | 90.10% | 2131 |
| Random | Calibrated | 30.40% | 0.040612 | 0.003875 | 0.022243 | 90.09% | 2131 |

The constant control lost more than .002 bits per target under
both learned gates. This supports [F527](../00527-recsa-assignment/README.md)'s
earlier finding that the initial weight should depend on the question.

## Decision checks

For Calibrated, the table gives gains over Original on each
fixed schedule. First target measures the prediction before
any of the 32 answers become available. Brackets are 95%
percentile intervals from 5,000 paired draws with seed 5491.
Sample 12 whole streams of 128 stories with replacement per
shard. Fits and schedules stay fixed.

| Policy | Balanced change | First target change |
|---|---:|---:|
| First | .000144 [−.000081, .000388] | −.000102 [−.002143, .002053] |
| Visible | −.000022 [−.000155, .000108] | −.000069 [−.001274, .001105] |
| Address | .000072 [−.000052, .000196] | .000492 [−.000641, .001793] |
| Random | .000140 [−.000002, .000276] | −.000380 [−.001560, .000949] |

Success required improved calibrated predictions and the fixed
F576 quality, work and safety thresholds. The expected random
assignment gives equal weight to Calibrated First and unchanged
Both, saving .022265. Missing cost and harm compare against Both.

| Required | Visible, primary | Address |
|---|---:|---:|
| Positive gain with positive lower bound | Negative point | Inconclusive |
| Retain at least 95% | 93.23% | 93.67% |
| Positive lower bound over 90% | .000797 [.000411, .001211] | .000907 [.000432, .001353] |
| Positive advantage over expected random including lower bound | .000754 [.000339, .001163] | .000863 [.000493, .001254] |
| Extra missing cost at most .001, upper bound below .002 | .001247 [.000613, .001968] | .001080 [.000446, .001792] |
| At most two percentage points more harmed | +2.25 | +1.99 |
| Save at least 15% hidden and output rows | 20.02%, 18.18% | 20.02%, 18.18% |

## Cost, verification and limits

Each gate keeps [F576](../00576-recsa-secondvalue/README.md)'s
3,130,368 hidden and 1,769,472 output rows. Always one keeps
2,347,008 and 1,376,256. Both keeps 3,913,728 and 2,162,688.
This is CPU replay of the saved outcomes. Deployment adds one
scalar logit, an affine transform and a sigmoid per single
reading. Routing and budget decisions do not change. No reader
was retrained and no timing was measured.

Preflight recovered the original First costs on both panels and
Both on evaluation, the F576 schedules and all padded counts.
Exchanging initial weights changed forecasts. Altering the last
16 answers left the earlier scores fixed. The synthetic test
recovered the designed optimum (2, −1). Sequential and direct
continuation likelihoods agreed within 2 × 10⁻¹¹ bits.

Fresh execution reproduced every trace. A separate CPU audit
refit all 5,151 grid points in log space, reconstructed the
frozen gates and used differences in cumulative costs to
recover every prediction. It verified the rows, intervals
and decisions. Both development suites passed.

Use the [Makefile](Makefile) with pinned archives under `DATA`
and a fresh `OUT`. Run `make test preflight`, check admission,
then `make run verify`. The two open panels shared no canonical
documents, exact passages or exact prompts. The stories and
search method changed together on transfer. No closed exam.

**Next** test an explicit refusal on single-reading requests.
Compare with random refusal at the same rate and count the
lost gains as well as the harms converted to ties. This will
not save reading work if the refusal requires a priced passage.
