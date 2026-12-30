# F419 · A date bit restored 833 old hits and cost 913 newer ones

**Negative.** [Plan](../tasks/00407-subword-datecal.md)
· [Checks](../tasks/00407-subword-datecal.json)
· [Replay](../dev/subword_datecal.py) · [Scoring](../dev/datecal_probe.py)
· [Tests](../dev/test_subword_datecal.py) · [CPU audit](../dev/audit419.py)
· Source `c7f877ad` · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00419/001_datecal/verified.json)

**A perfect choice of writing date could find at most 15.00% of
original targets if it preserved the rankings within each date.**
Full refresh reached 45.02% on those targets. Calibrating scores
helps older records compete, but their within-date ranking also
needs repair.

## Same search, different scoring

Replay [F417](../00417-subword-vintages/README.md)'s frozen Pair
reader on two banks of 1,024 records. Each is a 64-subword TinyStories
passage written either at initialization of the two continuations
or after the first 12,288 updates. Each date occupies 512 slots.
Swap the dates and score again so each quote has its target once at
each date. Pair encodes the same literal 16-subword quotes after
another 12,288 updates. This gives 8,192 trials per date, paired by
quote. The score is FP64 cosine to the mean of each record's four
FP16 projections. Every method sees all 1,024 scores.

**Raw** chooses the highest score. **Center** subtracts the mean of
all 512 scores with the candidate's writing date, independently per
query. **Standard** also divides by their population standard deviation.
**Margin** compares the gap between the top two standardized scores
at each date and takes the winner from the date with the larger gap.
A single bit labels each candidate. No method receives the target date
except **Known date**, an evaluation-only ceiling choosing the highest
raw score on the correct date. **Wrong** standardizes with damaged labels.
Each false group contains 256 candidates from each real date.
**Refresh** decodes and re-encodes every original and intermediate root
with Pair to replace the keys while keeping the roots unchanged.

| Method | Original first / 8,192 | Intermediate first / 8,192 | First, equal dates | Intermediate winner |
|---|---:|---:|---:|---:|
| Raw | 0 · 0% | 3,711 · 45.30% | 22.65% | 99.99% |
| Center | 49 · 0.60% | 3,703 · 45.20% | 22.90% | 98.86% |
| Standard | 833 · 10.17% | 2,798 · 34.16% | 22.16% | 58.06% |
| Margin | 816 · 9.96% | 2,570 · 31.37% | 20.67% | 51.00% |
| Wrong | 0 · 0% | 3,572 · 43.60% | 21.80% | 100% |
| Known date | 1,229 · 15.00% | 3,711 · 45.30% | 30.15% | 50% |
| Refresh | 3,688 · 45.02% | 3,694 · 45.09% | 45.06% | 50.02% |

Only 1,229 of 8,192 original targets rank first among the 512
original records in their mixed bank. Standard chose 67.78% of
those eligible hits. It kept 75.40% of the 3,711 eligible intermediate
hits. Raw already found all eligible intermediate targets. Even a
perfect choice between those two finalists would leave 14.90
percentage points on the table overall compared with Refresh.

| Method | Eligible hits taken, original / intermediate | Found and read all 64, original / intermediate |
|---|---:|---:|
| Raw | 0% / 100% | 0% / 42.65% |
| Center | 3.99% / 99.78% | 0.57% / 42.55% |
| Standard | 67.78% / 75.40% | 9.73% / 32.17% |
| Margin | 66.40% / 69.25% | 9.44% / 29.69% |
| Wrong | Changes order | 0% / 41.19% |
| Known date | 100% / 100% | 14.27% / 42.65% |
| Refresh | Changes order | 42.70% / 42.50% |

## Which conditions failed?

Use 5,000 paired bootstrap draws of records within each bank,
keeping all four quotes and both date assignments together.
Seed 4191. Differences are percentage points of first-place success,
conditional on these two banks, frozen weights and open records.

| Comparison | Estimate | Paired 95% interval |
|---|---:|---:|
| Standard minus Raw, original | +10.17 | [9.28, 11.06] |
| Standard minus Raw, intermediate | −11.15 | [−11.90, −10.40] |
| Standard minus Raw, equal dates | −0.49 | [−1.04, 0.09] |
| Standard minus Wrong, original | +10.17 | [9.28, 11.06] |
| Standard minus Center, original | +9.57 | [8.74, 10.42] |
| Center minus Raw, equal dates | +0.25 | [0.15, 0.36] |
| Refresh minus Raw, equal dates | +22.41 | [21.55, 23.29] |

Standard passed the five-point original-target gain and beat the
damaged tags. It missed the five-point tolerance on intermediate
targets. The overall gain also missed its positive point threshold,
though the interval includes zero. A preference closer to 50% can
still cost accuracy. Margin shows this especially clearly.

| Standard | Bank 1 | Bank 2 | First quarter | Second | Third | Fourth |
|---|---:|---:|---:|---:|---:|---:|
| Original | 10.47% | 9.86% | 7.28% | 12.60% | 13.72% | 7.08% |
| Intermediate | 33.74% | 34.57% | 25.05% | 41.89% | 44.43% | 25.24% |

## Cost, scope and checks

For Standard, record the date bit, find the two raw maxima and
compute two means and standard deviations for each 1,024-row scan.
No stored keys change. Refresh needs one decode and another encode
per indexed root before search. The CPU replay reused F417's
projections and full refreshed keys. It took 8.96 seconds for the
combined scoring pass on a shared machine, excluding extraction,
verification and scoring intervals. No fitting, new model calls or
closed data. These literal quotes do not test semantic retrieval,
sparse search or many changes of writer.

A synthetic test initially applied its artificial score shift twice
across orientations. Resetting the fixture between them fixed the
test before any setup measurement. All four tests and seven setup
groups passed. The raw and refreshed winners matched F417 on
every query. Fresh-process replay reproduced the saved choices.
A separate CPU self-review verified 131,072 choices, dates, exact
reads, 28 intervals and the decision.

Use the [Makefile](Makefile) with F257 and F417 on CPU.

```sh
export OUT=$(mktemp -d)
make test preflight
# Inspect setup.json and record admission before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
