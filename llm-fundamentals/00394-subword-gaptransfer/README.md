# F394 · Training across gaps failed to help a new reader

**Negative for both writers.** [Plan](../tasks/00382-subword-gaptransfer.md)
· [Checks](../tasks/00382-subword-gaptransfer.json)
· [Study](../dev/subword_gaptransfer.py) · [Scoring](../dev/gaptransfer_probe.py)
· [Tests](../dev/test_subword_gaptransfer.py) · [CPU audit](../dev/audit394.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00394/001_gaptransfer/verified.json)

A new reader put four interrupted fragments in order **9.66%** of the
time using messages from a writer trained on touching fragments.
Giving the writer equal practice at both distances yielded **9.51%**.
Its accuracy on touching pieces fell from 74.38% to 67.01%. Practicing
only across gaps hurt both scores. The advantage seen with the
writer's own forecasts in [F366](../00366-subword-distance/README.md)
did not carry over to this reader.

## Keep the task fixed and change the writer

F366 continued the same [Split](../00354-subword-relative/README.md)
tree and teacher for 8,192 updates. All three writers learned to
reconstruct the same altered passages. Their other task was to
predict a hidden neighbor's representation. **Near** practiced with
touching fragments. **Far** skipped 16 subwords between fragments.
**Blend** gave each distance half the examples in every batch.
These forecasts drew on the same windows but different clean words.

Freeze each writer. Encode four pieces of 16 subwords independently
and keep two FP16 vectors per piece. Replace the original forecasts
with a fresh [F388 Joint reader](../00388-subword-transferread/README.md)
trained for 4,096 steps on the same 262,144 examples, seed and
schedule. Also evaluate F388's saved reader on the earlier Split
writer. The readers learn both the order of the pieces and whether
they touch. At test time they see only shuffled messages.

For each of 24 orders, sum its probabilities over both possible
distances and choose the largest total. To predict distance, sum
over orders instead. Only the original complete order counts.
Chance is 4.17% for ordering and 50% for distance.

## New four-piece test on 3,840 stories

Use the [F386](../00386-subword-confirm/README.md) report stories,
each once with touching pieces and once with 16 subwords omitted
at each join. The mean weights these two order scores equally.

| Writer | Touching | Gap 16 | Mean | Distance correct |
|---|---:|---:|---:|---:|
| Split before continuation | 69.11% | 9.84% | 39.48% | 84.21% |
| Near | 74.38% | 9.66% | 42.02% | 87.32% |
| Blend | 67.01% | 9.51% | 38.26% | 83.88% |
| Far | 53.88% | 8.57% | 31.22% | 77.08% |
| Mix of Near and Far | 72.01% | 8.91% | 40.46% | 85.98% |

Blend recovered 365 interrupted orders against Near's 371, and
lost 283 touching orders on net. All five methods missed the 15%
interrupted target. All reached 50% touching. Far also missed 80%
distance recognition. Knowing that the pieces were separated
and knowing how to order them proved different skills.

| Difference in percentage points | Touching, paired 95% interval | Gap 16, paired 95% interval |
|---|---:|---:|
| Blend minus Near | −7.37 [−8.59, −6.17] | −0.16 [−1.02, +0.70] |
| Far minus Near | −20.49 [−22.14, −18.85] | −1.09 [−2.08, −0.10] |
| Mix minus Blend | +5.00 [+3.93, +6.07] | −0.60 [−1.38, +0.18] |

Both Blend and Far missed the required three-point gap improvement
and exceeded the five-point limit on local loss. Intervals use 5,000
paired story resamples. Differences use unrounded scores.

**Mix** averages Near and Far probabilities over the 48 combinations
before either choice. It uses two writers and two readers. Near alone
beat it on both placements. Even telling a switch to use Near on
touching pieces and Far on gaps gave 41.47% overall, below Near alone.
Crediting a question whenever either specialist succeeded gave 46.55%.
That last diagnostic needs the correct answer to select between them.

## Does the sample explain the difference from F366?

Each cell shows exact order on touching pieces followed by gap 16.
The two F388 panels stay separate from the primary test.

| Reader and stories | Split | Near | Blend | Far | Mix |
|---|---:|---:|---:|---:|---:|
| New reader on F388 main, 3,840 | 68.91 / 9.71 | 75.13 / 9.84 | 67.71 / 10.03 | 54.82 / 8.80 | 73.41 / 9.30 |
| New reader on F388 earlier, 8,192 | 74.18 / 13.79 | 77.60 / 13.37 | 71.80 / 14.04 | 59.18 / 12.81 | 76.35 / 13.50 |
| F366 original forecasts on the same 8,192 | 56.63 / 6.18 | 60.79 / 6.27 | 40.84 / 7.57 | 10.40 / 9.13 | — |

All entries are percentages. On the same 8,192 stories, Far's own
forecasts beat Near's across gaps by 2.86 points. With the new
readers, Far minus Near was −0.56 points [−1.31, +0.20]. The new
reader recovered considerably more local order from Far's messages.
It still lagged Near by 18.42 points. No method passed the deployment
test on either additional panel. A different reader or objective
could recover information this comparison missed. One seed, repeated
open stories and changes in clean word exposure limit the conclusion.

## Checks and reproduction

Use source `5ef7a7b6`, GPU 0 (3090), the [Makefile](Makefile) and the
F366, F386 and F388 archives with their dependencies. All eight primary
writer and placement checks exceeded 99% exact 16-subword recovery.
The lowest was Near on gap 16 at 99.62%. Setup reproduced Split Joint
on both earlier panels. It checked the writers' shared initialization
and histories, reader initialization, gradients on both heads, frozen
writers, probability mixing, permutations and decision thresholds.

Both dev suites passed. The three reader fits took 4.4, 7.3 and 7.0
seconds for Near, Blend and Far respectively, excluding encoding and
evaluation. Reloading the saved readers and rebuilding messages
reproduced the arrays and scores. An independent CPU audit confirmed
the orders, distance decisions and paired intervals on all three
samples. No closed material.

```sh
export OUT=$(mktemp -d)
make test preflight
# Check setup.json and record admission before fitting.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
