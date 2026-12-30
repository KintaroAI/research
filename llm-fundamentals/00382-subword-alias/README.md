# F382 · Two hidden words can address a table, with modest accuracy

**Negative on the comparison to simple word counts.** From four
contexts per hidden word, Paired selected the right verb group on
122/384 trials (31.77%) and the right adjective group on 110/384
(28.65%). Each beat 12.5% chance. When both addresses had to be
correct, it retrieved **8.99%** of the instructions. TF-IDF got
**9.84%**. The [registered test](../tasks/00370-subword-alias.md)
required a lead of at least one percentage point over the strongest
control.

### What worked on a real lookup

In the first episode, the first correctly addressed pair was
*created* and *green*. We show the words here to explain the result.
The lookup received only grouped passages with each target replaced
by *did* or *good*.

| Hidden query | Two examples assigned to the selected address | Address |
|---|---|---:|
| created | decorated, wrote | Row 3 |
| green | red, blue | Column 7 |

The stored instruction was **51**. Replacing the table changed it to
**2** for the same query, without changing the model or recomputing
the addresses. Every cell in each table had a distinct value.

The table itself performs the join. This example's episode had 11
correct rows and nine correct columns out of 32 each, so the
lookup succeeded for exactly 11 × 9 = 99 of the 1,024 combinations.
There is **no additional learned composition** in that number.
We checked the identity across every method, episode and table.
Overall success is the mean of the 12 episode products. Multiplying
the two overall averages instead gives 9.10% for Paired. Reassignment
tests that the table can change while a key stays fixed. It adds
no independent observations or new evidence about category learning.

## Scores

Both axes used eight possible addresses and two demonstration words
per address. The nearest prototype is the normalized average of the
two demonstration vectors after centering on the support words alone
and normalizing. Each vector averages the same number of contexts
for one hidden identity. The frozen Paired model learned to match
neighboring text. The training controls are Copy, which learned
reconstruction, and Unpaired, which saw displaced neighboring text.

| Representation | Verb, 4 | Adjective, 4 | Both, 1 | Both, 4 | Both, 24 |
|---|---:|---:|---:|---:|---:|
| Paired key | 31.77 | 28.65 | 2.78 | 8.99 | 26.92 |
| Nearest individual Paired example | 29.17 | 28.13 | 2.20 | 8.40 | 24.41 |
| Paired stored message | 21.35 | 22.66 | 2.82 | 5.00 | 22.39 |
| Copy key | 16.67 | 20.57 | 2.85 | 3.37 | 8.32 |
| Unpaired key | 13.80 | 17.45 | 1.80 | 2.29 | 9.26 |
| Paired input embedding mean | 27.08 | 25.00 | 3.39 | 7.06 | 19.76 |
| TF-IDF | 32.03 | 30.99 | 2.76 | 9.84 | 29.89 |
| Shuffled support addresses | 10.16 | 10.68 | 1.43 | 1.16 | 1.20 |
| Paired, words visible | 42.71 | 39.58 | 4.57 | 16.79 | 35.21 |

All entries are percentages. Column numbers count passages per
alias. A random pair of addresses succeeds 1.56% of the time.
TF-IDF computed document frequencies only on the 16 demonstration
aliases. The visible-word diagnostic supplies the original inputs.

## When lexical similarity was ambiguous

We fixed the 11 queries per episode and axis with the smallest gap
between the two best TF-IDF addresses before scoring their answers.

| Four contexts | Verb /132 | Adjective /132 | Both /1,452 |
|---|---:|---:|---:|
| Paired key | 34 | 37 | 105 (7.23%) |
| TF-IDF | 28 | 32 | 72 (4.96%) |
| Input embedding mean | 28 | 26 | 74 (5.10%) |
| Visible Paired key | 51 | 51 | 204 (14.05%) |

At four contexts, Paired alone solved 42 ambiguous addresses and
TF-IDF alone solved 31. Outside this subset those counts were
77 and 98. With 24 contexts the ambiguous subset yielded 17.01%
exact for Paired and 9.02% for TF-IDF. Selection favors methods
with different errors from TF-IDF. These are diagnostics on reused
data. A combined rule would need a separate test.

## Uncertainty and limits

Only **64 words per axis** were available. Each was a query six
times. Permuting query labels 5,000 times within banks while holding
each word's permutation fixed across episodes gave p = 1/5,001
on each axis. No association in the shuffled samples matched the
observed scores. We resampled query words within each bank and
category, preserving their six trials together. Paired 95%
percentile intervals over 5,000 draws were 27.86–35.68% for verbs,
24.74–32.55% for adjectives and 7.23–10.80% for both. The margin
over the best control was −0.85 points (−2.91 to +1.19), recomputing
the maximum in each draw. The lead requirement failed, and the
interval allows advantages in either direction.

The estimates condition on the observed demonstrations. A word
also serves as a demonstration in other episodes. Treating the
12,288 table reads as independent would give misleading precision.
The experiment supplies word identity across passages, marker
locations, human grouping for the supports and the split into verb
and adjective axes. No trained classifier or model update. The result
cannot establish discovery of aliases or transfer to new categories.

## Verification

Reused 3,072 distinct [F358](../00358-subword-actions/README.md)
open stories in two disjoint banks per axis. We assigned all six
possible pairs of demonstration words per category in shuffled order,
then swapped banks. Four-context episodes used disjoint sets of
passages per word, two at each position. The one-context read
alternated positions. Every masked ID of the corresponding panel's
64 markers was removed. One extra *hot* ID in *hotdogs* became
*good*, slightly damaging that passage. All models decoded every
masked input exactly, including that edit. The known-good, damaged
support, stale table, tie and product checks passed.

Source `265223a3`. Eight tests passed. Replay matched all arrays
and scores exactly. The independent CPU audit checked input
replacement, archived keys, projections, assignment controls,
scores on both tables and word resampling. Use the [Makefile](Makefile)
with F358 and its dependencies on the 3090. No closed data. Logs and
raw arrays are under `~/data/research/llm-fundamentals/exp_00382/`.

```sh
export OUT=$(mktemp -d)
make test preflight
# Check the setup evidence and record admission before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
