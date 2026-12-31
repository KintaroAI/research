# F549 · Shared improved on both searches. Pointer missed its target.

**Shared replicated. Pointer and the combined replication were negative.**
[Plan](../tasks/00537-recsa-repeatread.md) · [Checks](../tasks/00537-recsa-repeatread.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00549/001_repeatread/verified.json)
· [Runner](../dev/recsa_repeatread.py) · [Audit](../dev/audit549.py)
· Source `91f9c352` · `exp/00549`

On different stories [F546](../00546-recsa-sharedprice/README.md)'s
Shared reader again kept the predictive benefit of the three forecasts
and improved it slightly. The average gain over Three was **.000532
bits per subword** [.000316, .000769] with RareKeys and **.000623**
[.000427, .000825] with the Even tree.

[F544](../00544-recsa-pointer/README.md)'s one-pass Pointer still
beat the uniform copy and unrelated passage controls. It kept
**58.61%** of Three's savings on RareKeys, just under the required
60%. With Even it kept **39.85%**. Pointer helped when the answer
appeared in the retrieved text. It assigned some probability to
memory IDs even when the answer was absent from both retrieved
passages. That made these other answers more expensive.

## Decisions

Shared needed 95% of Three's savings with a positive lower bound on
the margin above 90%. Require a positive lower bound over exchanging
its older weights. Missing cost over Three must be at most .001
with upper bound below .002. At most two percentage points more
missing trials can get worse than Recent.

| Test | RareKeys, primary | Even, transfer |
|---|---:|---:|
| Present savings retained | 102.84% | 103.16% |
| Margin over 90% present | .004607 [.004133, .005094] | .003857 [.003521, .004195] |
| Balanced savings retained | 102.62% | 103.66% |
| Margin over 90% balanced | .002565 [.002297, .002835] | .002322 [.002094, .002551] |
| Over exchanging weights | .016479 [.015254, .017756] | .013484 [.012711, .014283] |
| Extra missing cost | −.000044 [−.000216, .000112] | −.000319 [−.000536, −.000111] |
| Change in harmed missing trials | +3 of 3,072 | −9 of 3,072 |

Pointer needed 60% of Three's balanced savings and at least .010
saved when the source was present. Require positive lower bounds
against Recent, Count and Wrong with point margins of at least
.003 against Count and Wrong. Missing cost against Recent may
be at most .003 including the upper bound.

| Test | RareKeys, primary | Even, transfer |
|---|---:|---:|
| Balanced savings retained | 58.61% | 39.85% |
| Present savings | .018969 [.016575, .021614] | .012178 [.010395, .014085] |
| Balanced over Recent | .011913 [.009944, .013954] | .006772 [.005271, .008379] |
| Over Count | .010463 [.008695, .012283] | .006069 [.004817, .007358] |
| Over Wrong | .014801 [.012915, .016744] | .009261 [.007968, .010584] |
| Extra missing cost | −.004857 [−.006848, −.002895] | −.001366 [−.003103, .000300] |

The retention point target determined both Pointer failures. These
decisions do not establish a statistically reliable shortfall below
60% on the primary panel. The two search methods also differed.
On the same questions, RareKeys beat Even by .003241 [.001189,
.005207] balanced bits for Shared and .005141 [.003779, .006508]
for Pointer.

## Method and cost

Use [F542](../00542-recsa-calibration/README.md)'s open 3,072
questions in 24 ordered streams split evenly across two shards.
Each bank holds 49,152 passages. One bank contains the true
earlier passage for a question and the other lacks it. The two
banks differ by a group of stories. Store 128 subwords, hide 96,
observe 96 and score 32, revealing true answers after prediction.
The resumption time is supplied. These stories had been evaluated
with Two. They are disjoint from the F478 development stories.

RareKeys chooses the strongest lexical match and the strongest
folded key among the next 15. Even takes two passages from the 192
leaves visited in its tree. Both use frozen F370 keys. All readers
and scores use their original parameters. No weight updates occurred.

| Reader | F258 hidden positions | Vocabulary projections | Decision |
|---|---:|---:|---|
| Recent | 127 | 32 | Prompt alone |
| Three | 1,367 | 352 | Price the prompt from the last 64 of each passage. Forecast with both full passages and Recent |
| Shared | 637 | 352 | Price the prompt in each full forecast pass |
| Quick | 1,050 | 352 | Three with approximate separate checks |
| Two | 1,112 | 320 | Three with all old mass on its preferred passage |
| Tail | 509 | 352 | Shared using only the last 64 for both tasks |
| Cosine | 382 | 224 | Select one full passage before scoring |
| Pointer | 127 | 32 | Mix Recent with a learned distribution over both passages' subword IDs |
| Count | 127 | 32 | A trained gate with uniform copy weights |
| Wrong | 127 | 32 | Pointer given pairs shifted by half the panel within each bank, similarities recomputed |

Three and its variants use F524's scorer and update their relative
weights after each true subword, resetting between questions.
Exchange swaps Shared's two older weights. TailPrior takes Tail
weights and full forecasts. These offline controls use existing
scores. Counts exclude search and copy-head operations. No timing
claims are made here.

## Forecasts

Recent cost 2.413565 bits per subword. Positive savings mean fewer
bits per subword than Recent. Balanced averages present and missing
equally. Retained uses Three's balanced savings. First is the first
answer alone. Harmed counts trials whose 32 answers cost more than
Recent. Intervals use 5,000 paired bootstrap draws of whole streams
within shard, seed 5491, with both searches and banks kept together.

Repeated means the target ID occurs in the two retrieved passages.
Use that same partition even when a control reads a different
passage. Other is every remaining ID. Total lost counts bits only
on missing trials that got worse. Worst is the largest single
increase in bits for a missing trial.

### RareKeys

| Reader | Present | Missing | Balanced | Retained | First present | First missing | Harmed present | Harmed missing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Three | 0.035863 | 0.004789 | 0.020326 | 100.00% | 0.042900 | 0.005324 | 1,629 | 2,055 |
| Shared | 0.036883 | 0.004833 | 0.020858 | 102.62% | 0.043771 | 0.005910 | 1,624 | 2,058 |
| Quick | 0.035861 | 0.004790 | 0.020325 | 100.00% | 0.042830 | 0.005314 | 1,627 | 2,057 |
| Two | 0.034838 | 0.003226 | 0.019032 | 93.64% | 0.043279 | 0.004484 | 1,716 | 2,171 |
| Tail | 0.025096 | 0.005299 | 0.015197 | 74.77% | 0.029291 | 0.005719 | 1,582 | 1,935 |
| Cosine | 0.029726 | 0.003660 | 0.016693 | 82.13% | 0.039198 | 0.003831 | 1,794 | 2,211 |
| Exchange | 0.006732 | 0.002026 | 0.004379 | 21.54% | -0.007333 | -0.003696 | 2,026 | 2,154 |
| TailPrior | 0.035852 | 0.004791 | 0.020321 | 99.98% | 0.042867 | 0.005484 | 1,625 | 2,053 |
| Pointer | 0.018969 | 0.004857 | 0.011913 | 58.61% | 0.018885 | -0.000635 | 1,886 | 2,168 |
| Count | 0.002260 | 0.000639 | 0.001450 | 7.13% | 0.001235 | -0.000559 | 2,695 | 2,836 |
| Wrong | -0.002852 | -0.002925 | -0.002888 | -14.21% | -0.004963 | -0.004618 | 2,528 | 2,524 |

| Reader | Present repeated | Present other | Missing repeated | Missing other | Missing total lost | Worst |
|---|---:|---:|---:|---:|---:|---:|
| Three | 0.056478 | -0.000619 | 0.012805 | -0.008234 | 658.58 | 1.87 |
| Shared | 0.058093 | -0.000651 | 0.012872 | -0.008226 | 640.33 | 1.86 |
| Quick | 0.056477 | -0.000623 | 0.012800 | -0.008222 | 658.33 | 1.87 |
| Two | 0.055113 | -0.001042 | 0.010268 | -0.008213 | 730.69 | 1.87 |
| Tail | 0.038484 | 0.001402 | 0.010249 | -0.002742 | 545.27 | 1.83 |
| Cosine | 0.045497 | 0.001817 | 0.007636 | -0.002800 | 307.52 | 1.74 |
| Exchange | 0.016422 | -0.010416 | 0.009276 | -0.009752 | 736.66 | 1.97 |
| TailPrior | 0.056461 | -0.000620 | 0.012815 | -0.008245 | 658.48 | 1.87 |
| Pointer | 0.042544 | -0.022753 | 0.022303 | -0.023483 | 793.16 | 2.87 |
| Count | 0.004661 | -0.001987 | 0.002352 | -0.002142 | 106.08 | 0.30 |
| Wrong | -0.000556 | -0.006915 | 0.000277 | -0.008127 | 562.95 | 2.26 |

Retrieved text contained 62,811 of 98,304 present answers and 60,848 of 98,304 missing answers. The two candidates included the correct passage 1,052 times. Shared retained 102.84% of Three's present savings.

### Even

| Reader | Present | Missing | Balanced | Retained | First present | First missing | Harmed present | Harmed missing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Three | 0.029305 | 0.004685 | 0.016995 | 100.00% | 0.033476 | 0.006348 | 1,704 | 2,077 |
| Shared | 0.030231 | 0.005004 | 0.017617 | 103.66% | 0.035208 | 0.006506 | 1,702 | 2,068 |
| Quick | 0.029301 | 0.004686 | 0.016993 | 99.99% | 0.033503 | 0.006250 | 1,703 | 2,077 |
| Two | 0.027903 | 0.003282 | 0.015593 | 91.75% | 0.033320 | 0.002450 | 1,783 | 2,164 |
| Tail | 0.021094 | 0.005600 | 0.013347 | 78.54% | 0.026060 | 0.006075 | 1,649 | 1,920 |
| Cosine | 0.025292 | 0.003955 | 0.014623 | 86.05% | 0.031275 | 0.006891 | 1,862 | 2,228 |
| Exchange | 0.005956 | 0.002312 | 0.004134 | 24.32% | -0.008771 | 0.000115 | 2,070 | 2,197 |
| TailPrior | 0.029289 | 0.004679 | 0.016984 | 99.94% | 0.033467 | 0.006321 | 1,705 | 2,076 |
| Pointer | 0.012178 | 0.001366 | 0.006772 | 39.85% | 0.009056 | -0.000774 | 1,956 | 2,178 |
| Count | 0.001302 | 0.000104 | 0.000703 | 4.14% | 0.000411 | -0.000841 | 2,747 | 2,846 |
| Wrong | -0.002545 | -0.002431 | -0.002488 | -14.64% | -0.004473 | -0.003605 | 2,518 | 2,518 |

| Reader | Present repeated | Present other | Missing repeated | Missing other | Missing total lost | Worst |
|---|---:|---:|---:|---:|---:|---:|
| Three | 0.049664 | -0.000006 | 0.014527 | -0.008320 | 757.82 | 1.96 |
| Shared | 0.050783 | 0.000642 | 0.013983 | -0.006861 | 683.94 | 1.97 |
| Quick | 0.049652 | 0.000001 | 0.014520 | -0.008308 | 758.07 | 1.96 |
| Two | 0.048026 | -0.001068 | 0.012813 | -0.009310 | 823.09 | 1.97 |
| Tail | 0.033926 | 0.002620 | 0.012123 | -0.003017 | 623.98 | 1.86 |
| Cosine | 0.041040 | 0.002618 | 0.008285 | -0.001765 | 337.96 | 1.90 |
| Exchange | 0.014547 | -0.006414 | 0.009618 | -0.007341 | 771.79 | 1.95 |
| TailPrior | 0.049627 | 0.000008 | 0.014513 | -0.008314 | 757.66 | 1.96 |
| Pointer | 0.041000 | -0.029317 | 0.025548 | -0.030583 | 1145.39 | 4.76 |
| Count | 0.003570 | -0.001963 | 0.001728 | -0.002043 | 112.85 | 0.30 |
| Wrong | -0.000229 | -0.005881 | 0.000346 | -0.006101 | 552.23 | 1.94 |

Retrieved text contained 58,011 of 98,304 present answers and 55,954 of 98,304 missing answers. The two candidates included the correct passage 890 times. Shared retained 103.16% of Three's present savings.

## Verification and limits

Use the [Makefile](Makefile) on a 4090 with a clean `OUT` and the
pinned archives under `DATA`. Run `make test preflight`, check the
[qualification criteria](../tasks/00537-recsa-repeatread.json),
then run `make run verify`.

Canonical documents were disjoint from F370, F376, F386 and F478.
We checked the exact record, prompt and answer windows against all
36,864 F544 fitting and validation offsets. The 256 separate pilots
saved .103163 bits with the correct passage versus −.120481 with
a cyclic shift. The required minimum was .02. Both searches
reproduced F542 Two. Historical controls reproduced all eight F546
readers, Count and Wrong. Candidate exchange and altered suffixes
confirmed the pricing checks and forecast alignment.

The first launch stopped before the comparison. Converting a cached
natural log to bits on the CPU differed from F258's GPU operation by
up to 3.55 × 10⁻¹⁵. The [original log](/home/user/data/research/llm-fundamentals/exp_00549/initial-attempt/run.log)
is retained. Moving that conversion to the GPU restored exact
agreement. We added the cache check to preflight and repeated
qualification with identical observations and thresholds.

A fresh process reproduced both deployments. An independent CPU
audit checked candidate alignment, priors, prefix forecasts,
copy probabilities from the saved hidden states, paired intervals
and decisions. The closed exam stayed sealed. This result concerns
two disjoint panels within the same corpus and bank size. A useful
next check is whether the exact RareKeys list can be retrieved
quickly enough for Shared to be practical.
