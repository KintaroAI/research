# F00105 · Should a backup wait for two failed checks?

**Complete · 27 December 2026** · Tag `exp/00105` · [Router](../dev/backup_patience.py) (`a686e2bb`) · [Plan](../tasks/00093-backup-patience.md) · [Reproduce](Makefile)

**Waiting reduced interruptions from 226 to 32 on the same 499 visits with a vote.
Only two of twelve cases met both limits.** Waiting helped returning stories
but overspent on every ordinary and repeated stream. Keep continuous voting
as the quality reference.

[Compare votes](/home/user/data/research/llm-fundamentals/exp_00105/comparison.html) · [Scores by offset](/home/user/data/research/llm-fundamentals/exp_00105/summary.json) · [Independent audit](../dev/verify_patience.py)

## One change to [F100](../00100-backup-access/README.md)

Use the same [F98](../00098-rolling-backup/README.md) forecasts, seed 2701. S is
Shakespeare, G and H are stories from different sources. SG and GS give the earlier
training order. After 16 G excerpts we have a frozen backup plus two changing
predictors. After 20 or 40 total G excerpts the original stream continues with
512 H excerpts. Each has 128 targets. H is ordinary, swaps i and o, or starts with
repeated z. Archived updates are identical across conditions. No new training.

Every 32 characters spend eight backup forecasts checking whether the backup
alone beats the moving pair by more than 0.03 bits per character. A success starts
or continues voting and clears any pending failure. Stop after **one** failed
check (F100) or **two consecutive** failures. Apply the decision after the
eighth target. Split or merge voting mass with the moving sibling at transitions
and keep the original switch probability of 1/256. Carry the clock, probabilities
and pending decision across boundaries. Score 32 alternative visits per source
from the same final state. The rule never sees the visit labels.

Adoption requires lower mean G loss after swaps and all twelve cases passing.
Average offsets 0, 8, 16 and 24 equally in each case. Require each 128-target
visit mean and H stream loss within +0.03 of continuous voting (Always). Charge
a backup vote and simultaneous check once. Require at most half of Always's
backup forecasts on stream H in every case.

## Old G stories returning after the spelling swap

| Rule | 8 targets | 32 | 64 | 128 | H stream cost | G visit cost |
|---|---:|---:|---:|---:|---:|---:|
| Always | 2.50118 | 2.22366 | 2.09778 | 2.04626 | 100% | 100% |
| Fixed clock from F100 | 2.47211 | 2.24922 | 2.18523 | 2.16236 | 50% | 50% |
| One | 2.51281 | 2.27968 | 2.15275 | 2.10641 | 35.97% | 74.39% |
| Two | 2.51281 | 2.27968 | 2.14505 | 2.07979 | 45.07% | 82.18% |

These are cumulative mean bits per character, lower is better. The four swap cases
and four offsets reuse the same 32 passages. Of 512 visits, 13 never got a vote.
Both rules took a median of 24 targets to join on the other 499.

Divide excess loss in each period by **all** return targets. The initial delay
contributed +0.02878 under both rules. Later silence fell from +0.02809 to
+0.00354 and voting from +0.00327 to +0.00121. The remaining +0.03353 gap is
mostly the first delay. The periods change with the decision rule.

## Accounting for all cases

Two passed quality on 10/12 and budget on 4/12. The overlap was 2/12, both GS
swaps. One passed 8/12, all eight outside the swaps. Across the 3,145,728
possible stream H backup forecasts, One used 1,306,296 (41.53%) and Two used
1,698,480 (53.99%). Two moving predictors still ran throughout. These are
logical forecasts. Cache rebuilding, runtime and storage savings are unmeasured.

Gaps below are relative to Always. Visit columns use 128 targets. Paid is the
share of H stream backup forecasts.

| History | One G | Two stream | Two G | Two S | Two H | Two paid |
|---|---:|---:|---:|---:|---:|---:|
| SG-plain-20 | +0.01059 | +0.00199 | +0.00594 | -0.00214 | +0.00090 | 64.93% |
| SG-plain-40 | +0.00990 | +0.00201 | +0.00514 | -0.00214 | +0.00077 | 65.38% |
| SG-io-20 | +0.06953 | +0.00227 | +0.04055 | -0.00605 | +0.00247 | 45.58% |
| SG-io-40 | +0.06943 | +0.00230 | +0.04138 | -0.00600 | +0.00244 | 46.14% |
| SG-repeat-20 | +0.00897 | +0.00280 | +0.00382 | -0.00202 | +0.00206 | 53.03% |
| SG-repeat-40 | +0.00925 | +0.00296 | +0.00390 | -0.00195 | +0.00199 | 53.11% |
| GS-plain-20 | +0.00604 | +0.00102 | +0.00236 | -0.00397 | +0.00054 | 61.34% |
| GS-plain-40 | +0.00561 | +0.00106 | +0.00216 | -0.00398 | +0.00044 | 62.09% |
| GS-io-20 | +0.05183 | +0.00205 | +0.02687 | -0.00690 | +0.00142 | 43.82% |
| GS-io-40 | +0.04978 | +0.00214 | +0.02532 | -0.00692 | +0.00132 | 44.74% |
| GS-repeat-20 | +0.00494 | +0.00192 | +0.00138 | -0.00225 | +0.00155 | 53.72% |
| GS-repeat-40 | +0.00468 | +0.00200 | +0.00119 | -0.00227 | +0.00153 | 54.03% |

## Verification and next question

The one-check arm reproduced F100 decisions and target losses. A separate
implementation recomputed both policies and all twelve decisions from the
raw forecasts. A second run reproduced all twelve trace archives, summary
and offline viewer byte for byte. Eight Python tests and the CUDA suite
passed. From this folder run `make run verify page OUT=/tmp/f105-new` with
a fresh directory and the F98 and F100 archives in their original locations.
The closed exam stayed sealed.

A future test could spend saved checks sooner after an unexpectedly bad
prediction by the active pair. Compare at equal forecast counts against
periodic checks and keep the ordinary streams in the budget test.
