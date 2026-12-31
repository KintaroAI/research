# F582 · A learned alarm from previous local predictions

[Plan](../tasks/00570-recsa-changeprice.md) · [Checks](../tasks/00570-recsa-changeprice.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00582/001_changeprice/verified.json)
· [Fit and thresholds](/home/user/data/research/llm-fundamentals/exp_00582/001_changeprice/fit.npz)
· [Detector](../dev/recsa_changeprice_model.py) · [Runner](../dev/recsa_changeprice.py)
· [Scoring](../dev/recsa_changeprice_score.py) · [Model checks](../dev/audit582_model.py)
· [Independent audit](../dev/audit582.py) · Source `8237883e` · `exp/00582`

**Inconclusive at the 80% target.** The learned detector retained
**82.98%** of Original's benefit from the displaced source, up
from Four's 43.57%. On unchanged text it used **2,339 of 11,704**
original calls, or 19.98%. Every point threshold passed. The
margin above 80% was .000718 bits per target, with a 95%
interval of [−.001123, .002329].

A simpler control nearly matched it. An unusually surprising
single observed token under the 512-token local model was a
useful cue to try memory. Peak retained **82.15%** using 20.37%
of the calls. Detect's advantage over Peak was only .000199
[−.000667, .001049]. This does not establish that fitting
a return classifier adds value over the simple alarm.

## What the alarm sees

Keep [F579](../00579-recsa-permute/README.md)'s earlier lookup
decision **Original** as the outer permission. Once every 32 IDs,
compare the costs of 512 and 96 tokens of local context. If
the longer context already explains the observed evidence at
least four bits better, Original skips the call. This evidence
resets every 128 steps. **Four** additionally requires a four-bit
lead for adaptive local context over the 512-token path, accumulated
from the start of the 512-step forecast window.

Keep all Four calls. For remaining Original permissions, allow
an extra call if the alarm exceeds its frozen threshold. Otherwise
follow the same no-lookup forecast as [F575](../00575-recsa-defer/README.md).
All paths update their weights from actual previous outcomes,
including on refusals. **Never** still gets exact continuation
votes from long context. **Anchor** limits votes to the latest
512 positions.

* **Detect** uses the last 32 observed prediction costs for the
  512-, 96- and 32-token contexts and their three pairwise
  differences. Each channel supplies the mean, population
  standard deviation, minimum and maximum on the last 4, 8, 16
  and 32 positions, plus the largest suffix sum. The very first
  decision uses only the visible V512 and V96 prices, duplicating
  V96 where the 32-token channel is unavailable.
* **Peak** uses the largest observed 512-context cost.
  **Total** uses its 32-position sum. **Suffix20** uses the
  largest suffix sum of the advantage of 96 over 512, with
  a newly calibrated threshold.
* **Suffix**, **Lower** and **HalfBit** reuse
  [F581](../00581-recsa-alarm/README.md)'s fixed thresholds of
  four, two and half a bit respectively.

No passage contents, votes, return positions, story identity
or future outcomes enter a deployed alarm.

## Fit and calibration

Reuse [F537](../00537-recsa-selective/README.md)'s regularized
logistic regression. Standardize the 102 inputs, weight the
two classes equally and fit a single intercept and 102 coefficients
with penalty .01 and an unpenalized intercept.

The fitting label marks a decision inside the first 128 positions
since an unannounced return in [F564](../00564-recsa-phase/README.md).
Use its saved ending position minus remaining story length to
locate the return. All other fitting rows are negative.

| Source | Windows | Eligible decisions | Positive |
|---|---:|---:|---:|
| F564 Interrupted | 2,048 | 11,085 | 1,831 |
| F564 Intact | 2,048 | 13,261 | 0 |
| F567 Stories, first 992 | 992 | 7,553 | 0 |
| Total | 5,088 | 31,899 | 1,831 |

Fit only on Original calls outside Four. In [F567](../00567-recsa-tape/README.md)
skip the next 32 windows, then use its last 1,024 Stories windows
as a separate calibration segment. Even including histories,
511 tokens separate the fitting windows from calibration.
The later F579 pilot begins at least 33,151 tokens after
calibration. F567 and F579 occupy distinct positions of the
same F257 open report. F564 used curated open stories and filler.
These are reused development probes. Exact positions alone do
not establish document or corpus independence.

Original permitted 7,686 calibration calls and Four already
made 70. Keep those 70 and spend at most 1,467 more on the
highest-scoring remaining permissions. The cutoff is the
first score outside the allowance. Require a strictly larger
score to call, including on later windows. Each rule spent
exactly 1,537 calibration calls. Apply the threshold online
on F579 without other requests, rescoring or quota adjustment.

| Detector | Cutoff learned on F567 Stories |
|---|---:|
| Detect | −0.545115 logistic score before sigmoid |
| Peak | 14.224296 bits on one token |
| Total | 84.640246 bits over 32 tokens |
| Suffix20 | 1.448998 bits over the most favorable suffix |

## F579 transfer

Each of 1,536 windows has 512 predictions with a 128-ID span C
beginning at an unannounced phase between zero and 383. Intact
is original text, B A C, where A has 128 IDs and B 4,096.
Interrupted exchanges A and B, moving A back just before B.
Removed replaces only that earlier A with a different passage.
Target text and recent context at return are shared by those
last two conditions. Blocks can cut through words or sentences.

Gain is the savings over Never on interrupted C in bits per
predicted subword. Specific subtracts the corresponding savings
on Removed. Retained divides this difference by Original's
difference. Each call column includes all 24,576 decisions on
the named condition, even outside C. The final column gives
the fraction of Original calls spent on intact text.

| Rule | Gain | Specific | Retained | Interrupted | Removed | Intact | Intact share |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.024455 | 0.024129 | 100.00% | 14817 | 14817 | 11704 | 100.00% |
| Never | 0.000000 | 0.000000 | 0.00% | 0 | 0 | 0 | 0.00% |
| Four | 0.010837 | 0.010512 | 43.57% | 6230 | 6230 | 71 | 0.61% |
| Suffix | 0.012962 | 0.012530 | 51.93% | 6634 | 6634 | 350 | 2.99% |
| Lower | 0.016356 | 0.016009 | 66.35% | 7695 | 7695 | 1458 | 12.46% |
| HalfBit | 0.020922 | 0.020569 | 85.25% | 10933 | 10933 | 5940 | 50.75% |
| Peak | 0.020489 | 0.019823 | 82.15% | 8616 | 8616 | 2384 | 20.37% |
| Total | 0.020031 | 0.019443 | 80.58% | 8582 | 8582 | 2328 | 19.89% |
| Suffix20 | 0.017389 | 0.017009 | 70.49% | 8377 | 8377 | 2343 | 20.02% |
| Detect | 0.020711 | 0.020022 | 82.98% | 8746 | 8746 | 2339 | 19.98% |

Detect saved 80.02% of the calls on unchanged text. On
interrupted windows it made 8,746 calls versus 14,817. A
budget calibrated on unedited text does not impose a fixed cap
as the content changes.

### Early recovery

The first four columns below give savings over Never on
successive 32-ID parts of interrupted C. Contact counts windows
with at least one lookup during C whose earlier read overlapped
A. The final three columns count windows where C cost more than
Anchor by over 10⁻¹⁰ bits in total, out of 1,536 per condition.

| Rule | First | Second | Third | Last | Contact | Harm interrupted | Harm removed | Harm intact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.044506 | 0.033108 | 0.016124 | 0.004082 | 901 | 216 | 276 | 1367 |
| Never | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0 | 238 | 266 | 1345 |
| Four | 0.002123 | 0.021347 | 0.015638 | 0.004238 | 604 | 239 | 267 | 1345 |
| Suffix | 0.004505 | 0.026970 | 0.015915 | 0.004457 | 665 | 236 | 267 | 1345 |
| Lower | 0.014169 | 0.031224 | 0.015878 | 0.004153 | 753 | 232 | 269 | 1345 |
| HalfBit | 0.028231 | 0.034901 | 0.016421 | 0.004136 | 855 | 212 | 270 | 1354 |
| Peak | 0.028198 | 0.034004 | 0.015787 | 0.003968 | 826 | 211 | 270 | 1349 |
| Total | 0.024518 | 0.035010 | 0.016482 | 0.004115 | 845 | 206 | 272 | 1347 |
| Suffix20 | 0.016240 | 0.033686 | 0.015383 | 0.004249 | 787 | 225 | 270 | 1350 |
| Detect | 0.026554 | 0.035652 | 0.016590 | 0.004047 | 867 | 204 | 271 | 1352 |

On the first 32 targets Detect recovered .026554 bits per ID,
up from .002123 with Four. Original saved .044506. The
detector cannot notice a new segment from its outcomes before
the first decision after some of that segment has been seen.
In the next 32, Detect slightly exceeded Original's point
estimate. No superiority test was set for these individual parts.

During the scored C span, Detect issued calls covering 59.81%
of tokens in Interrupted and Removed, and 9.88% in Intact.
The corresponding Peak figures were 56.45% and 9.30%.
Original covered 73.92% and 47.09%. The large number of
intact losses against Anchor includes very small losses, many
also present under Never.

## Decision and comparisons

Use 5,000 paired circular resamples of 64 consecutive windows
per block with seed 5792. The intervals are conditional on the
fitted detector, banks and cutoffs. Point failure is negative
and a bound failure alone is inconclusive.

| Detect requirement | Point and paired 95% interval |
|---|---:|
| At least .005 gain on Interrupted with positive lower bound | .020711 [.017803, .023994] |
| At least .005 after subtracting Removed with positive lower bound | .020022 [.017148, .023261] |
| Positive specific gain of Original | .024129 [.020586, .028037] |
| Positive extra specific gain over Four | .009509 [.007485, .011802] |
| Nonnegative margin above 80% of Original | .000718 [−.001123, .002329] |
| At most .002 extra cost per intact target over Anchor | .000057 [−.000037, .000140] |
| Nonnegative spare calls per intact window under the quarter budget | .382161 [.323405, .437016] |

Compare the learned alarm with controls given the same
calibration allowance. Positive differences favor Detect on
source-specific savings. No correction across these descriptive
comparisons.

| Control | Detect minus control | Control decision |
|---|---:|---|
| Peak | .000199 [−.000667, .001049] | Inconclusive |
| Total | .000579 [.000030, .001145] | Inconclusive |
| Suffix20 | .003013 [.001648, .004656] | Negative |

Peak and Total also missed only the lower bound on retention.
Suffix20 missed the point threshold. HalfBit retained 85.25%
but spent 50.75% of the original calls. Higher spending alone
can recover some of the missed value.

## Verification and limits

Before admission we bound the F564, F567, F575, F579 and F581
archives by hash. The checks included actual training eligibility,
history gaps, changed future scores at all 16 decision times,
poisoned unused passage prices, threshold ties and logistic
optimality on fixtures. Preflight reproduced control forecasts
on 32 windows per variant.

Full replay matched the F581 control costs, calls, contacts,
harm counts, coverage, quarter gains, intervals and decisions.
A fresh process reproduced the detector, cutoffs and predictions.
The independent CPU check reconstructed local features and return
labels, checked the penalized logistic optimum by its gradient,
recovered thresholds and decisions, rebuilt the forecasts from
joint probabilities and checked every paired interval and verdict.
Both development suites passed. The closed exam stayed sealed.

Use the [Makefile](Makefile) with `g++`, a fresh `OUT` and pinned
archives under `DATA`. Run `make test preflight`, check admission,
then `make run verify`. CPU replay measures lookup decisions
and forecast costs. The local predictors still run. No latency,
energy or end-to-end speedup has been established.

**Next** freeze Peak and Detect and compare them on a larger,
independent return panel. Use Peak as the simple reference.
The open question is whether the retained fraction reliably
exceeds 80% and whether paying for a fitted detector adds value.
