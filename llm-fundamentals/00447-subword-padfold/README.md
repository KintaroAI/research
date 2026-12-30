# F447 · Does full padding change the long-gap result?

[Plan](../tasks/00435-subword-padfold.md)
· [Gates](../tasks/00435-subword-padfold.json)
· [Test](../dev/test_subword_padfold.py)
· [Study](../dev/subword_padfold.py)
· [Pairing and scores](../dev/padfold_probe.py)
· [CPU audit](../dev/audit447.py)
· Source `3f9c18bf` · `exp/00447`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00447/001_padfold/verified.json)

**The full 1,396-story verdict holds.** With matched
batches, Regroup chose the correct source 513 times versus
398 for Wide. Its prediction advantage grew slightly from
.004742 to .004822 bits per new subword. The missing-source
test still passed by just .000057 bits on the lower bound.
Both banks now give exactly the same recent-only and
supplied-source forecasts for every story.

## Savings at a gap of 96

All numbers use the same 1,396 eligible histories in each
bank condition. Savings are in bits per new subword over
Recent. Reached, finalist and winner count the true record
among the 192 opened, two priced and one selected.

| Search | Reached | Finalist | Winner | Present before | Present padded | Missing before | Missing padded |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wide | 749 | 419 | 398 | .023572 | .023558 | .002106 | .002110 |
| Fold | 749 | 477 | 448 | .025731 | .025794 | .002487 | .002483 |
| Regroup | 922 | 548 | 513 | .028314 | .028380 | .002430 | .002419 |

At a known address the reader's cost was 2.334093 compared
with 2.439826 for Recent. The known address measures opportunity
and is unavailable to the search methods.

## Paired checks

We used the same 5,000 paired draws as F443, seed 4432,
plus 100,000 draws with seed 4471 to check sensitivity to
bootstrap sampling. Intervals are the 2.5th to 97.5th
percentiles over whole stories. The second draw count
uses the same data and serves only as a sensitivity check.

| Regroup advantage | Point | 5,000 draws | 100,000 draws |
|---|---:|---:|---:|
| Over Wide with source | +.004822 | [+.000772, +.008924] | [+.000891, +.008808] |
| Over Wide without source | +.000310 | [−.000943, +.001574] | [−.000937, +.001561] |
| Over Recent without source | +.002419 | [+.001071, +.003965] | [+.001067, +.003918] |
| Finalist rate over Wide, percentage points | +9.24 | [+6.81, +11.75] | [+6.73, +11.82] |

Regroup cleared .001 with a positive lower bound for present
savings over Wide. Its two missing-source checks exceeded
−.001 and finalist coverage exceeded −1 percentage point,
including lower bounds. The **missing-source difference
against Wide still includes zero**. The original lower
bounds were −.000930 and −.000923 for the two draw counts.
The new bounds remain close to −.001. Individual errors
when the source is missing are still possible.

## What padding changed

The first 1,376 queries of each bank had identical inputs,
scores and choices throughout. In the two final groups
of 20, query vectors, paths, visited records, finalists,
ranking and winners were also identical. The hierarchy
and record placement matched throughout.

* In every arm, observed costs for the two candidates
  differed on 8 of 40 tail queries. Reference costs,
  resulting scores and all four forecast costs (Recent,
  known address, selected record and mixture) differed on
  40 of 40. These included 19 present and 21 missing cases.
* Fold and Regroup both increased the weight of the same
  correct selection from 6.25% to 75%. In bank 1 at row
  1,381 (zero-based), question 3,010 scored −.600955
  before and −.591867 after, crossing −.600564. No other
  weight decision changed.
* The change in Regroup's lead over Wide was +.000080
  [−.000003, +.000243] with the source and −.000015
  [−.000030, −.000003] without it on the 5,000 draws.
  The one question with a changed weight contributed
  .110708 of the .111057 summed present change across
  all stories. This is a small numerical sensitivity
  in a fixed model.

## Why run this control?

[F443](../00443-subword-repfold/README.md) compared ways of
finding the earlier 128 subwords of a story. For the longest
gap, it hid 96 subwords before the 96 observed subwords and
predicted the next 32. The two banks hold 24,576 records each.
For each of 1,396 open stories one bank contains the right
record and the other lacks it. There are 700 correct records
in the first bank and 696 in the second. Without the retrieved
record, the same **Recent** forecast should apply to both
banks and to the two shorter gaps.

The original final reader batch in each bank had 20 queries.
Recent costs differed from the archived short-gap values for
all 40 of those queries, affecting 39 distinct stories. Dropping
the 39 moved the lower bound on one safety check past its
threshold, but that also changed the sample. Here we kept
**every** story and changed only batching. The shorter tests
remain as reported in F443.

## Fixed methods

[Wide, Fold and Regroup](../dev/timefold_index.py) share
the F370 encoder and F258 reader. Wide builds a hierarchy on
each record's last 64 subwords. Fold retains this hierarchy
and ranks its 192 candidates with the sum of both halves'
unit vectors. Regroup uses this sum for ranking and its
direction to build the hierarchy. The two top choices are
priced on observed subwords. The selected record's forecast
starts at 75% weight if accepted or 6.25% otherwise, with
the rest on Recent. Update mixture weights after each answer
becomes known. No new training or calibration.

Append 140 queries to each bank for full groups of 512
during encoding and 32 during reading. Copy the first 140
queries, then verify from scratch in reverse order with
copies from the opposite end. Require all duplicated outputs
to equal the original outputs, restore original order and
exclude artificial rows from every statistic. Compare the
original and padded costs on the same whole-story draws,
preserving both banks, all methods and their pairings.

Each modeled search uses 1,214 comparisons, 1,302 logical
reader positions, and a 16,875,008-byte index including
the original text. Each padded arm budgets 3,729,408
comparisons and 3,999,744 reader positions for 3,072
queries. The 280 extra rows cost 339,920 comparisons
and 364,560 positions, a 10.03% increase over 2,792
real queries. These are logical costs per arm. The
study shares Recent scores, also runs supplied-address
checks and uses a shared GPU.

## Setup, verification and limits

On the original RTX 4090 all 512 archived vectors and 512
reference forecasts matched. Unpadded Recent reproduced the
two sets of 20 mismatches. Padded queries in either order
matched the short-gap Recent control at every token. On 86
separate pilot cases a correct address cost 2.159307 bits
against 2.268587 for Recent and 2.405998 for a rotated
record. Both gains exceeded .02. Changing later answers
left the first cost unchanged.

A fresh run in reverse order matched all retained arrays
and all 280 duplicate queries matched their originals.
The CPU audit reconstructed the windows, hierarchy, candidate
prices, mixtures, coverage and both paired bootstrap results.
For reproduction use [the Makefile](Makefile) with a new
`OUT`, F443 and dependencies under `DATA`, the original
TinyStories data47 and the same GPU type. Run
`make test preflight`, examine the gates, then
`make run verify`. For the weight example compare
`g96-b1-route.npz` field `Regroup-score` at row 1381
in F443 and F447. For the savings change use
`Regroup[0,1090] - Wide[0,1090]` in `table96.npz`.

This corrects a numerical difference on reused F376
development stories. The shorter gap results are unchanged.
There was no new sample or closed exam. Keep full batches
and check the missing-source margin on a disjoint set of
longer histories before assuming that it generalizes.
