# F395 · Do two-view predictions transfer across interruptions?

**Primary inconclusive · Secondary success**
· [Plan](../tasks/00383-subword-streammix.md)
· [Scoring](../dev/streammix_probe.py)
· [Study](../dev/subword_streammix.py)
· [Tests](../dev/test_subword_streammix.py)
· [CPU check](../dev/audit395.py)
· Source `489f2731` · `exp/00395`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00395/001_streammix/verified.json)

**Keeping both predictions available improved on choosing one
at every gap**, including when the earlier passage was absent.
With 96 missing subwords and the passage available, the learned
tree's savings rose from 0.01353 to **0.02041 bits per new
subword**. The two-view rule cost 17.06% more logical reader
positions across all gaps.

The learned tree beat literal lookup under the same two-view
rule at gaps 32 and 96. **At gap zero the difference was
uncertain.** The registered primary claim required a clear
advantage at every gap.

## What changed

Recover the exact predictions from [F389](../00389-subword-streambank/README.md).
Each query has 96 observed subwords. The earlier record contains
64 subwords from the same story. The gap between them is 0, 32
or 96 subwords. Each of 3,840 stories has one trial with its
record in the bank of 24,576 passages and one without it.
The three isolated replays rotate all stories through all gaps.
No rule is told the gap or whether the passage is present.

**Tree** uses F389's Two selection. **Rare** uses Rare2. Each
checks two candidates and chooses the one that makes the query
cheapest to predict. Keep each search's chosen passage and
acceptance unchanged. Use the same three policies as
[F392](../00392-subword-donor/README.md).

* **Hard** commits to the passage plus recent text if accepted.
  Otherwise use recent text alone, called Suffix.
* **Half** mixes the two predictions equally if accepted. Use
  Suffix alone for a decline. Keep the weights fixed.
* **Soft** starts the passage at 75% if accepted and 6.25% if
  declined. Give Suffix the rest. After predicting a subword,
  multiply each weight by the probability that view gave the
  newly revealed true answer and renormalize. Reset before the
  next trial.

All costs are bits per new subword on the same 32 targets.
Only earlier true targets are visible at prediction time. A
positive saving means lower cost than Suffix, including in the
missing column. The frozen reader's weights never change.

## Learned search versus literal lookup

For the primary test, Tree Soft must beat Rare Soft in the
source-present bank and lose at most 0.001 in the other bank.
The paired lower bounds must exceed zero and −0.001 respectively.

| Gap | Present gain | Paired 95% interval | Missing gain | Paired 95% interval | Decision |
|---:|---:|---:|---:|---:|---|
| 0 | +0.000433 | −0.001962 to +0.002820 | +0.000148 | −0.000637 to +0.000920 | Inconclusive |
| 32 | +0.002140 | +0.000087 to +0.004182 | +0.000524 | −0.000259 to +0.001272 | Success |
| 96 | +0.005251 | +0.002935 to +0.007586 | +0.000195 | −0.000512 to +0.000900 | Success |

The lower bound at gap 32 barely cleared zero. All missing
intervals include zero but exclude a loss of 0.001 bits.
The search comparison includes each system's own calibrated
initial decision.

**Where the advantage came from at gap 96.** Tree picked the
correct passage on 1,239 trials and Rare on 826. Across all
3,840 present trials the correct winners contributed +0.019051
bits of savings for Tree and +0.013715 for Rare. Other winners
contributed +0.001359 and +0.001444 respectively. The difference
on correct picks accounted for the entire observed advantage.
These are descriptive contributions. Which records win differs
between the searches.

### Did Soft widen the lead?

Compare the present Tree advantage with both methods using
Hard against the same advantage with both using Soft.

| Gap | Hard lead | Soft lead | Change | Paired 95% interval for change |
|---:|---:|---:|---:|---:|
| 0 | +0.000164 | +0.000433 | +0.000269 | −0.000545 to +0.001047 |
| 32 | +0.002681 | +0.002140 | −0.000541 | −0.001645 to +0.000526 |
| 96 | +0.003472 | +0.005251 | +0.001779 | +0.000442 to +0.003165 |

Use 5,000 paired bootstrap draws with seed 3951. The unit is
one story with both banks, all gaps and both retrieval methods
held together. Keep choices, schedules and banks fixed.
Descriptive intervals are unadjusted. The text overlaps F392,
so the result concerns transfer under changed memory contents
and distances.

## Soft versus Hard with the same retrieved passage

The secondary test required positive gains with positive lower
bounds for Tree Soft over Tree Hard on **both** support conditions
at **every** gap. It passed on all six comparisons.

| Gap | Present gain | Paired 95% interval | Missing gain | Paired 95% interval |
|---:|---:|---:|---:|---:|
| 0 | +0.002854 | +0.002177 to +0.003564 | +0.003532 | +0.002923 to +0.004172 |
| 32 | +0.004633 | +0.003796 to +0.005535 | +0.003648 | +0.003044 to +0.004298 |
| 96 | +0.006882 | +0.005733 to +0.008092 | +0.003205 | +0.002619 to +0.003801 |

At gap 96 this increased the savings by 50.87%. The total
0.02041 bits recovered 25.77% of the opportunity measured by
handing the correct passage to F389's reader.

### All six methods

| Gap | Search | Hard present | Half present | Soft present | Hard missing | Half missing | Soft missing |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Tree | +0.019539 | +0.018029 | +0.022393 | −0.001512 | +0.000542 | +0.002020 |
| 0 | Rare | +0.019374 | +0.017628 | +0.021959 | −0.001696 | +0.000131 | +0.001872 |
| 32 | Tree | +0.014016 | +0.013058 | +0.018649 | −0.001444 | +0.000339 | +0.002204 |
| 32 | Rare | +0.011335 | +0.011184 | +0.016509 | −0.001474 | +0.000141 | +0.001680 |
| 96 | Tree | +0.013529 | +0.013030 | +0.020411 | −0.000980 | +0.000507 | +0.002225 |
| 96 | Rare | +0.010057 | +0.009739 | +0.015159 | −0.000862 | +0.000380 | +0.002030 |

Half reduced the missing-source cost but lost some present
savings at the shortest gaps. Soft improved on Half in both
conditions. These two policies differ in the starting weight,
whether a declined passage remains available and whether the
weights update with evidence.

| Tree comparison | Gap | Present gain | Paired 95% interval | Missing gain | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Half vs Hard | 0 | −0.001509 | −0.002391 to −0.000597 | +0.002054 | +0.001516 to +0.002623 |
| Half vs Hard | 32 | −0.000958 | −0.001745 to −0.000169 | +0.001783 | +0.001319 to +0.002284 |
| Half vs Hard | 96 | −0.000499 | −0.001316 to +0.000318 | +0.001487 | +0.001043 to +0.001959 |
| Soft vs Half | 0 | +0.004363 | +0.003593 to +0.005126 | +0.001478 | +0.001007 to +0.001983 |
| Soft vs Half | 32 | +0.005591 | +0.004689 to +0.006545 | +0.001865 | +0.001363 to +0.002391 |
| Soft vs Half | 96 | +0.007381 | +0.006214 to +0.008605 | +0.001718 | +0.001246 to +0.002192 |

## Why do declined passages still help?

With the source present at gap 96, Tree Soft earned +0.005731
bits on declined trials. Those same decisions contributed zero
under Hard or Half. This accounts for most of the +0.006882
gain over Hard. After seeing all 32 outcomes, **176 initially
declined winners** had more than half the weight. Another 146
initially accepted winners ended below half.

Each contribution below divides its subgroup's savings by all
3,840 trials in that row. The two contributions add to the
method's total, subject to rounding. The last two columns show
mean final passage weights after the last true answer within each
subgroup. Hard and Half keep accepted winners at 100% and 50%
respectively and declined winners at zero. Their savings thus
come entirely from accepted trials.

| Search | Gap | Source | Accepted | Accepted contribution | Declined contribution | Final if accepted | Final if declined |
|---|---:|---|---:|---:|---:|---:|---:|
| Tree | 0 | Present | 1,356 | +0.020236 | +0.002156 | 78.93% | 8.96% |
| Tree | 0 | Missing | 208 | +0.000017 | +0.002003 | 58.19% | 8.02% |
| Tree | 32 | Present | 997 | +0.014589 | +0.004060 | 78.43% | 10.70% |
| Tree | 32 | Missing | 186 | −0.000116 | +0.002320 | 58.54% | 8.37% |
| Tree | 96 | Present | 898 | +0.014680 | +0.005731 | 77.39% | 11.39% |
| Tree | 96 | Missing | 179 | +0.000117 | +0.002108 | 61.03% | 8.11% |
| Rare | 0 | Present | 1,252 | +0.019932 | +0.002028 | 79.41% | 8.85% |
| Rare | 0 | Missing | 170 | −0.000291 | +0.002163 | 53.44% | 8.03% |
| Rare | 32 | Present | 864 | +0.012289 | +0.004221 | 76.59% | 10.23% |
| Rare | 32 | Missing | 155 | −0.000215 | +0.001895 | 55.36% | 7.79% |
| Rare | 96 | Present | 687 | +0.010855 | +0.004304 | 76.75% | 9.89% |
| Rare | 96 | Missing | 143 | +0.000083 | +0.001947 | 58.98% | 7.98% |

At gap 96 in the **missing** bank, 104 declined Tree winners
also rose above half. The estimates track prediction quality.
They do not certify that a passage came from the same story.

### After further writes

One randomized group of 1,920 stories was queried after the
source writing wave, another 1,920 after two additional waves.
The latter had 6,144 to 10,653 intervening records. Soft helped
on average in both groups. These groups contain different
stories so comparisons across the columns are descriptive.

| Search | Gap | Present now | Present later | Missing now | Missing later |
|---|---:|---:|---:|---:|---:|
| Tree | 0 | +0.023072 | +0.021713 | +0.002290 | +0.001750 |
| Rare | 0 | +0.024516 | +0.019403 | +0.002268 | +0.001476 |
| Tree | 32 | +0.018696 | +0.018602 | +0.002611 | +0.001798 |
| Rare | 32 | +0.017938 | +0.015081 | +0.002158 | +0.001202 |
| Tree | 96 | +0.019888 | +0.020933 | +0.002622 | +0.001828 |
| Rare | 96 | +0.016267 | +0.014052 | +0.001912 | +0.002148 |

## Bounds and cost

Let the initial weight on the passage be `p`. Updating by
observed likelihood after each prediction makes the total
sequence probability exactly the weighted sum of the two
sequence probabilities. The mixture keeps at least `1 − p`
times the Suffix sequence probability. Over the entire 32-subword
prediction window, the extra bits above
Suffix can therefore be at most `−log₂(1 − p)`. That gives two
bits for accepted passages and 0.093110 bits for declined ones.

| Search | Hard positions | Half positions | Soft positions | Worst Soft excess if accepted | Worst if declined |
|---|---:|---:|---:|---:|---:|
| Tree | 24,367,616 | 24,853,264 | 28,523,520 | 1.999567 | 0.093109 |
| Rare | 24,332,224 | 24,747,641 | 28,523,520 | 1.997999 | 0.093109 |

These are logical reader positions for all 23,040 trials.
Each uses 920 positions for pricing and a reference. Charge
191 for the passage view and 127 for Suffix whenever used.
Soft pays 1,238 every time. Compared with Hard that adds 17.06%
for Tree and 17.23% for Rare. [Search and rebuild work](../00389-subword-streambank/README.md#cost-of-keeping-the-memory-current)
is unchanged. This CPU replay measures exact log scores of
observed answers. It does not measure live latency or performance
when generating its own continuation.

## Reproduction and remaining question

Matched all six original F392 methods on both support conditions.
The two Hard policies exactly reproduced F389's 1,474,560
per-target costs. Six tests passed. Repeating the computation
matched all scores and weights. An independent CPU audit rebuilt
the schedule and paired addresses, checked price winners and
decisions, derived posteriors directly from cumulative prefix
likelihoods and reproduced the bounds, costs, intervals and tests.
No fitting, GPU inference or closed data access was needed.

Use this directory's [Makefile](Makefile) with `DATA` pointing
to the archived F389 and F392 studies.

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check the [gates](../tasks/00383-subword-streammix.json) against
`$OUT/setup.json` before continuing.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

The verification command runs the CPU audit. For the archived
[tables](/home/user/data/research/llm-fundamentals/exp_00395/recount.log)
export `t` pointing to the directory containing `001_streammix`
and `py` pointing to the study interpreter. Run
`bash "$t/recount.log"`.

To isolate the value of changing the weights, the next clean
comparison would keep Soft's initial weights and both views
unchanged while disabling updates after each answer.
