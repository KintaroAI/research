# F271 · Does predictive search work with new actors and grammar?

**Complete · Five of six passed, overall negative** · [Plan](../tasks/00259-subword-roles.md)
· [Panel](../dev/subword_role_panel.py) · [Evaluation](../dev/subword_roles.py)
· [Tests](../dev/test_subword_roles.py) · [Audit](../dev/audit271.py)
· Source `8351732a` · `exp/00271`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00271/001_roles/verified.json)

**Transfer held up for new names and new verbs, but a small change
in sentence structure exposed the limit.** With names absent from
the transfer task, the [F265](../00265-subword-consequence/README.md)
key chose the correct reversal 100% of the time in familiar frames
and 99.03% with “sent” and “took”. Given “Then A gave B the O again.”
and an opposite-order candidate it fell to 38.30%.

## Paired search against the exact reversal

Keep every weight frozen. The query and its correct candidate can
mention the two actors in the same order or the opposite order.
The alternative reverses the roles while holding the words fixed.
Each cell has 4,224 decisions. The comparison uses familiar candidate
templates throughout. Familiar means familiar individual actors with
unseen pairings. New means twelve names not used in the transfer task.
The open story model could have seen those names before.

| Actors | Query | Same order | Opposite | Opposite 95% interval | Both transfer directions correct, opposite | Pass |
|---|---|---:|---:|---:|---:|---|
| Familiar | Original | 100% | 100% | 100–100% | 100% | Yes |
| Familiar | New verbs | 100% | 100% | 100–100% | 100% | Yes |
| Familiar | No to/from | 83.03% | 80.59% | 79.21–81.96% | 71.31% | Yes |
| New | Original | 100% | 100% | 100–100% | 100% | Yes |
| New | New verbs | 100% | 99.03% | 97.30–100% | 98.06% | Yes |
| New | No to/from | 82.27% | 63.19% | 59.59–66.67% | 44.84% | No |

Both raw Vector and F265 Order got 100% in every same-order cell
and 0% for every opposite order. Thus the opposite-order column
also gives the percentage-point advantage of Consequence over
Order. The three methods each made 8,448 distinct keys per panel.
All 16,896 original messages and every oracle return decoded exactly.
No ties occurred, so correct address selection and exact opening
agree. The last cell still had a positive nearer-minus-farther
advantage of 26.37 points [19.18, 33.33]. The pooled score hides
the failure on one of the two query patterns.

### Which construction broke?

The test required each individual frame above chance for both orders.
Here A is the donor, B the new holder and O the object. Actor sets
are approximately frequency matched. On opposite-order trials the
average drop across these two patterns for new names was 17.40 points
[13.52, 21.45]. Individual patterns changed much more.

| Query | Familiar same | Familiar opposite | New same | New opposite |
|---|---:|---:|---:|---:|
| Then A gave B the O again. | 66.05% | 61.17% | 64.54% | 38.30% |
| B was given the O by A. | 100% | 100% | 100% | 88.07% |

Changing word order also changes positions and grammar. The passive
retains “by” as a clue. The experiment cannot identify exactly which
cue the map learned.

### Search and free prediction came apart

The maps predict vectors for a scripted return. Ask the frozen text
reader to decode those predicted vectors *directly*, without opening
a stored candidate. In the new-name group retrieval is often excellent
even when the model cannot spell out its own predicted return.

| Query | Familiar exact return | New exact return | New first actor | New last actor | New object |
|---|---:|---:|---:|---:|---:|
| gave | 100.00% | 52.65% | 73.86% | 73.58% | 100.00% |
| got | 100.00% | 47.73% | 63.64% | 77.27% | 100.00% |
| handed | 100.00% | 51.61% | 72.35% | 73.67% | 100.00% |
| received | 100.00% | 48.86% | 64.39% | 77.65% | 100.00% |
| sent | 100.00% | 21.78% | 57.58% | 43.18% | 100.00% |
| took | 100.00% | 19.89% | 37.31% | 58.71% | 100.00% |
| gave B | 0.00% | 0.00% | 0.00% | 0.00% | 72.06% |
| was given | 3.98% | 0.00% | 0.00% | 19.13% | 100.00% |

## Exploratory check after the primary result

A binary choice can be won by knowing a single actor. For each
opposite-order search, keep its query and candidate template, and
let **all 1,056 events** for that template compete. The following
are first-place counts from the [additional CPU check](../dev/subword_role_search.py).
It uses the original saved bytes and reproduces every binary vote,
chosen address and opened message. This analysis came after the
registered outcome and does not change the decision.

| Actor set | Original | New verbs | Gave B the O | Passive |
|---|---:|---:|---:|---:|
| Familiar | 4,224/4,224 | 4,224/4,224 | 0/2,112 | 1,357/2,112 |
| New | 4,224/4,224 | 4,046/4,224 | 0/2,112 | 537/2,112 |

The familiar double-object queries won 1,292 of 2,112 reversals but
did not win a single full search. Changing just the donor left the
correct key ahead in 20,547 of 21,120 comparisons. Changing only the
recipient left it ahead in **1,007 of 21,120**. That construction
specifically failed to identify the recipient. Conversely, the 4,224
correct full searches for original grammar and new names survived
an exact return rate of only 2,121/4,224. Two flawed forecasts
can still agree on an event.

## Boundaries and reproduction

All sources and derived targets passed the open literal overlap and
segmentation checks. Direct message exchanges, scripted and damaged
controls, original key bytes and exact fresh replay passed. Six local
tests, the 152,064-choice audit and both shared test suites passed.
Intervals use 5,000 resamples of whole pairs. Pairs share actors,
and a small set of fixed templates supplies the roles. The test
cannot establish general event understanding. No further training
or closed exam. Next, compare the predicted key against independently
encoded actual return clauses, breaking symmetry between query and
candidate errors.

Use the [Makefile](Makefile), archived F257, F259 and F265 inputs
and F146 open cache. PCI device 0 was the RTX 3090. Use PyTorch
2.10.0+cu128, NumPy 2.4.2 and tokenizers 0.22.2.

```sh
export CUDA_VISIBLE_DEVICES=0 CACHE=/tmp/tinystories-f146
export OUT=$(mktemp -d)
make test preflight
```

Check the [registered controls](../tasks/00259-subword-roles.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
../dev/venv/bin/python -B ../dev/subword_role_search.py "$OUT"
```
