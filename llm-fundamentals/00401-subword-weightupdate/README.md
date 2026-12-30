# F401 · Does updating the weights of two predictions help?

**Negative** · [Plan](../tasks/00389-subword-weightupdate.md)
· [Scoring](../dev/weightupdate_probe.py)
· [Study](../dev/subword_weightupdate.py)
· [Tests](../dev/test_subword_weightupdate.py)
· [CPU check](../dev/audit401.py)
· Source `411f7a19` · `exp/00401`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00401/001_weightupdate/verified.json)

**A fixed mixture captured most of the earlier improvement.**
With the source present and 96 subwords omitted, choosing one
prediction saved 0.01353 bits per new subword. Mixing two at
fixed weights saved 0.01852. Updating those weights as answers
arrived raised savings to 0.02041. The update accounted for
about **27% of the improvement** over the original choice.

Updating helped on present trials at gaps 32 and 96. It had
no clear benefit on present trials at zero gap or when the
source was missing. That missed the registered requirement for
an improvement in both conditions at every gap. Updating did
substantially limit the worst individual losses.

## Compare the same two predictions

Reuse [F395](../00395-subword-streammix/README.md)'s archived
probabilities for the 32 answers following each 96-subword
query. One view sees just the recent query, called **Suffix**.
The other prepends the 64-subword winner of a two-candidate
comparison. Tree uses learned search and Rare uses literal
lookup. Keep the original passage and the acceptance decision
from each search in [F389](../00389-subword-streambank/README.md)'s
rolling banks. Each story has a trial with the source present
and one missing at all three hidden gaps.

The table gives the initial probability weight on the
passage view. Give the remainder to Suffix.

| Rule | If accepted | If declined | Views computed |
|---|---:|---:|---|
| Calibrated | 75% | 6.25% | Both every time |
| Equal | 50% | 50% | Both every time |
| Accepted | 50% | 0% | Both on acceptance, Suffix otherwise |

Calibrated uses the previously calibrated **decision** to set
two hand-chosen weights. No weight was fitted here.

Within each row compare two policies.

* **Fixed** mixes probabilities at the initial weights for all
  32 predictions.
* **Update** begins with the same weights. Predict first, then
  multiply each weight by the probability its view gave to the
  observed answer. Normalize before the next prediction. Reset
  on the next trial. The Transformer stays frozen.

Calibrated Update repeats F395's Soft and Accepted Fixed repeats
Half. Each matched pair uses exactly the same reader positions.
All reported gains are bits saved per new subword, positive for
an improvement.

## Updating at the calibrated starting weights

The primary comparison required Tree Update to beat Tree Fixed
with positive lower bounds in every row and both banks. Negative
point estimates failed that condition even where the difference
was uncertain. Rare provides the corresponding literal control.

| Search | Gap | Present gain | Paired 95% interval | Missing gain | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Tree | 0 | −0.000065 | −0.000499 to +0.000371 | −0.000130 | −0.000474 to +0.000213 |
| Tree | 32 | +0.000810 | +0.000266 to +0.001364 | −0.000057 | −0.000425 to +0.000330 |
| Tree | 96 | +0.001891 | +0.001217 to +0.002621 | −0.000203 | −0.000533 to +0.000142 |
| Rare | 0 | +0.000220 | −0.000187 to +0.000655 | +0.000174 | −0.000181 to +0.000552 |
| Rare | 32 | +0.001142 | +0.000558 to +0.001771 | −0.000086 | −0.000425 to +0.000262 |
| Rare | 96 | +0.001108 | +0.000533 to +0.001717 | −0.000078 | −0.000411 to +0.000265 |

Use 5,000 paired bootstrap resamples of 3,840 stories with
seed 4011. Each draw keeps the three gaps, both banks and all
methods together. Choices and memory contents stay fixed.
The data and some policies were already studied. Secondary
contrasts are descriptive, with unadjusted intervals.

### Which trials benefited?

At gap 96 with the source present, initially declined Tree
winners contributed **0.001830 of the 0.001891 gain**, about
97%. At gap 32 they accounted for more than the net gain,
because updating on accepted trials lost a little. In the
missing bank, every winner is from another story.

These are Tree Calibrated Update gains over Fixed. Accepted
and declined contributions divide by all 3,840 trials and
sum to the gain. Early and late columns average within each
16-target half.

| Gap | Bank | Accepted | Declined | First 16 | Last 16 |
|---:|---|---:|---:|---:|---:|
| 0 | Present | −0.000228 | +0.000163 | −0.000196 | +0.000066 |
| 0 | Missing | +0.000017 | −0.000147 | −0.000320 | +0.000060 |
| 32 | Present | −0.000206 | +0.001016 | +0.000636 | +0.000984 |
| 32 | Missing | +0.000042 | −0.000100 | −0.000037 | −0.000077 |
| 96 | Present | +0.000061 | +0.001830 | +0.001841 | +0.001941 |
| 96 | Missing | −0.000002 | −0.000201 | −0.000041 | −0.000365 |

## Absolute savings over Suffix

| Search | Start | Gap | Present Fixed | Present Update | Missing Fixed | Missing Update |
|---|---|---:|---:|---:|---:|---:|
| Tree | Calibrated | 0 | +0.022458 | +0.022393 | +0.002150 | +0.002020 |
| Tree | Calibrated | 32 | +0.017839 | +0.018649 | +0.002262 | +0.002204 |
| Tree | Calibrated | 96 | +0.018520 | +0.020411 | +0.002428 | +0.002225 |
| Tree | Equal | 0 | +0.018128 | +0.018626 | −0.002318 | −0.001998 |
| Tree | Equal | 32 | +0.016533 | +0.017316 | −0.001453 | −0.001330 |
| Tree | Equal | 96 | +0.018486 | +0.019883 | −0.001959 | −0.001760 |
| Tree | Accepted | 0 | +0.018029 | +0.018647 | +0.000542 | +0.000364 |
| Tree | Accepted | 32 | +0.013058 | +0.013499 | +0.000339 | +0.000194 |
| Tree | Accepted | 96 | +0.013030 | +0.013755 | +0.000507 | +0.000351 |
| Rare | Calibrated | 0 | +0.021739 | +0.021959 | +0.001698 | +0.001872 |
| Rare | Calibrated | 32 | +0.015367 | +0.016509 | +0.001766 | +0.001680 |
| Rare | Calibrated | 96 | +0.014052 | +0.015159 | +0.002108 | +0.002030 |
| Rare | Equal | 0 | +0.016630 | +0.017962 | −0.002534 | −0.002130 |
| Rare | Equal | 32 | +0.013808 | +0.014862 | −0.002873 | −0.002795 |
| Rare | Equal | 96 | +0.011815 | +0.012957 | −0.002253 | −0.002132 |
| Rare | Accepted | 0 | +0.017628 | +0.018378 | +0.000131 | +0.000098 |
| Rare | Accepted | 32 | +0.011184 | +0.011553 | +0.000141 | +0.000108 |
| Rare | Accepted | 96 | +0.009739 | +0.010231 | +0.000380 | +0.000303 |

### Compare starting weights at equal cost

Starting each winner at a half caused average losses on every
missing bank for both methods. Starting high only after acceptance
and low otherwise gave positive averages in every case. In the
Tree missing trials at gap 96 the change was +0.004387 bits
for Fixed and +0.003985 for Update.

| Calibrated vs Equal | Search | Gap | Present gain | Paired 95% interval | Missing gain | Paired 95% interval |
|---|---|---:|---:|---:|---:|---:|
| Fixed | Tree | 0 | +0.004330 | +0.003329 to +0.005407 | +0.004468 | +0.003338 to +0.005626 |
| Fixed | Tree | 32 | +0.001306 | +0.000106 to +0.002516 | +0.003715 | +0.002543 to +0.004909 |
| Fixed | Tree | 96 | +0.000033 | −0.001289 to +0.001367 | +0.004387 | +0.003248 to +0.005589 |
| Fixed | Rare | 0 | +0.005109 | +0.004020 to +0.006185 | +0.004232 | +0.003080 to +0.005428 |
| Fixed | Rare | 32 | +0.001559 | +0.000338 to +0.002774 | +0.004638 | +0.003489 to +0.005816 |
| Fixed | Rare | 96 | +0.002237 | +0.000934 to +0.003512 | +0.004361 | +0.003173 to +0.005514 |
| Update | Tree | 0 | +0.003766 | +0.003036 to +0.004509 | +0.004017 | +0.003239 to +0.004831 |
| Update | Tree | 32 | +0.001333 | +0.000502 to +0.002172 | +0.003534 | +0.002719 to +0.004371 |
| Update | Tree | 96 | +0.000527 | −0.000369 to +0.001430 | +0.003985 | +0.003194 to +0.004813 |
| Update | Rare | 0 | +0.003997 | +0.003227 to +0.004775 | +0.004002 | +0.003198 to +0.004827 |
| Update | Rare | 32 | +0.001647 | +0.000794 to +0.002487 | +0.004475 | +0.003662 to +0.005286 |
| Update | Rare | 96 | +0.002203 | +0.001325 to +0.003068 | +0.004162 | +0.003350 to +0.004957 |

### Update versus Fixed at the alternative starts

For Tree with Accepted, updating helped when the source was
available but reduced the benefit when the source was missing.
Equal also showed a present gain at the longer gaps. The starting
decision and the way the prediction changes over time both matter.

| Start | Search | Gap | Present gain | Paired 95% interval | Missing gain | Paired 95% interval |
|---|---|---:|---:|---:|---:|---:|
| Equal | Tree | 0 | +0.000498 | −0.000229 to +0.001211 | +0.000321 | −0.000399 to +0.001081 |
| Equal | Tree | 32 | +0.000783 | +0.000029 to +0.001554 | +0.000124 | −0.000600 to +0.000879 |
| Equal | Tree | 96 | +0.001397 | +0.000672 to +0.002165 | +0.000198 | −0.000529 to +0.000941 |
| Equal | Rare | 0 | +0.001332 | +0.000615 to +0.002060 | +0.000404 | −0.000306 to +0.001124 |
| Equal | Rare | 32 | +0.001054 | +0.000336 to +0.001792 | +0.000077 | −0.000654 to +0.000813 |
| Equal | Rare | 96 | +0.001142 | +0.000372 to +0.001910 | +0.000121 | −0.000590 to +0.000838 |
| Accepted | Tree | 0 | +0.000618 | +0.000187 to +0.001046 | −0.000178 | −0.000325 to −0.000032 |
| Accepted | Tree | 32 | +0.000440 | +0.000048 to +0.000830 | −0.000145 | −0.000281 to −0.000004 |
| Accepted | Tree | 96 | +0.000725 | +0.000339 to +0.001129 | −0.000156 | −0.000276 to −0.000037 |
| Accepted | Rare | 0 | +0.000749 | +0.000324 to +0.001190 | −0.000032 | −0.000160 to +0.000102 |
| Accepted | Rare | 32 | +0.000369 | +0.000016 to +0.000723 | −0.000033 | −0.000166 to +0.000112 |
| Accepted | Rare | 96 | +0.000492 | +0.000140 to +0.000865 | −0.000077 | −0.000199 to +0.000043 |

## Can we drop a view to reduce cost?

For each of 23,040 trials the two pricing checks and reference
cost 920 logical reader positions. Suffix adds 127. The retrieved
view adds 191 whenever used. Accepted skips those 191 on declines.
Moving from Calibrated Update to Accepted Update also reduces
the initial accepted weight from 75% to 50%.

| Search | Gap | Positions saved | Present savings retained | Present change | Paired 95% interval | Missing change |
|---|---:|---:|---:|---:|---:|---:|
| Tree | 0 | 12.29% | 83.27% | −0.003745 | −0.004330 to −0.003193 | −0.001656 |
| Tree | 32 | 13.05% | 72.38% | −0.005150 | −0.005950 to −0.004374 | −0.002010 |
| Tree | 96 | 13.26% | 67.39% | −0.006655 | −0.007792 to −0.005603 | −0.001874 |
| Rare | 0 | 12.57% | 83.69% | −0.003582 | −0.004093 to −0.003091 | −0.001774 |
| Rare | 32 | 13.38% | 69.98% | −0.004957 | −0.005879 to −0.004036 | −0.001573 |
| Rare | 96 | 13.76% | 67.49% | −0.004928 | −0.005892 to −0.004036 | −0.001727 |

A separate contrast isolates skipping declined winners while
keeping the same 50% starting weight on accepted winners. At
gap 96, including declined Tree winners at 50% in Equal Update
saved +0.006128 bits on present trials over Accepted Update,
but lost 0.002111 bits on missing trials. The corresponding
paired intervals were +0.004482 to +0.007901 and −0.003309 to
−0.000967. Starting declined winners at a lower weight appears
useful for controlling this risk.

### Worst excess cost for an individual story

With initial weight p on the passage, Update retains at least
1 − p times Suffix's probability for the entire true sequence.
Its excess loss cannot exceed −log₂(1 − p) bits. This gives
a maximum of two bits at 75%, one bit at 50%, and about
0.09311 bits at 6.25%. Fixed mixes each word separately and
can accumulate larger losses.

The worst observations below are **total extra bits over
Suffix for a 32-subword trial**. Each position count applies
to either member of the matched pair.

| Rule | Search | Logical positions | Fixed worst | Update worst |
|---|---|---:|---:|---:|
| Calibrated | Tree | 28,523,520 | 6.417960 | 1.999567 |
| Calibrated | Rare | 28,523,520 | 7.509301 | 1.997999 |
| Equal | Tree | 28,523,520 | 7.395544 | 1.000000 |
| Equal | Rare | 28,523,520 | 5.631539 | 1.000000 |
| Accepted | Tree | 24,853,264 | 3.532094 | 0.999856 |
| Accepted | Rare | 24,747,641 | 4.623063 | 0.999333 |

### A cheaper implementation to test

Keep the calibrated two-view update for its long-gap gains
and protection against a bad match. The first cost to tackle
is repeated pricing. [Current pricing](../dev/subword_suffix.py)
runs the same candidate prefix at lengths 95, 127 and 159 to
score successive 32-ID chunks. The [reference](../dev/subword_storybank.py)
uses lengths 63 and 95. The [reader](../dev/subword_model.py)
is causal. A single pass at the longest length can, in principle,
produce all those logits.

That would take 2 × 159 + 95 = 413 positions before the two
final views, or **731 instead of 1,238** per question. Further
reuse of the two surviving attention caches could bring the
count to 413 + 2 × 32 = **477**. These are proposed logical
position counts. No such implementation was tested here.
Check numerical agreement at the original precision, decisions,
memory, output projection work and elapsed time before claiming
speed. Tree construction remains a separate expense.

## Verification and reproduction

Replayed the verified F389 schedules, winner choices and
acceptance thresholds. F395 Half and Soft costs and prediction
weights matched exactly. The first prediction matched in every
fixed and updating pair. Eleven tests passed, including future
disturbances, resets, probability normalization, rejection
masks, cost accounting and closed-form probability checks.

Repetition reproduced all outputs. The independent CPU audit
computed the odds from cumulative likelihoods of preceding
answers and rechecked individual costs and weights, worst losses,
intervals and decisions. This uses open teacher-forced traces
from a single frozen model. It does not show free generation
or adaptation of the model parameters. No closed data were used.

Use the [Makefile](Makefile) here with `DATA` pointing to the
fundamentals archives through F395.

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check the [gates](../tasks/00389-subword-weightupdate.json)
against `$OUT/setup.json` before continuing.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Verification includes the CPU audit. The archived
[tabulation script](/home/user/data/research/llm-fundamentals/exp_00401/recount.log)
also gives both half-window and grouped contributions for all
three starts and both search methods. Export `t` pointing to the
directory containing `001_weightupdate` and `py` pointing to the
study interpreter. Run `bash "$t/recount.log"`.
