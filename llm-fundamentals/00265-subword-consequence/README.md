# F265 · Predict the return to find the original transfer

**Complete · Passed** · [Plan](../tasks/00253-subword-consequence.md)
· [Messages](../dev/subword_return.py) · [Training](../dev/subword_consequence.py)
· [Tests](../dev/test_subword_consequence.py) · [Independent recount](../dev/audit265.py)
· Source `a7c9b420` · `exp/00265`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00265/001_consequence/verified.json)

**A predicted consequence can serve as a search key.** The original
[F259 Vector](../00259-subword-slots/README.md) messages recovered
every clause but failed all 4,216 opposite-order lookups in
[F260](../00260-subword-events/README.md). We froze both the writer
and reader. Predicting a scripted future from the two vectors fixed
all 4,216. A matched future that followed name order fixed none.

## The same lookup as F260

After “Then Ben handed the pen to Sue.” the new holder would return
the pen to Ben. Two different descriptions of that transfer now lead
to nearly the same predicted future. These are centered cosines from
group 350, comparison 10. Both candidate messages unpack exactly.

| Candidate | Order | Consequence |
|---|---:|---:|
| Then Sue got the pen from Ben. | 0.7400 | **0.9923** |
| Then Ben got the pen from Sue. | **0.9996** | 0.7364 |

The search key is a small network's prediction of the two frozen
vectors for “Later Sue passed the pen to Ben.” Order predicts the
same template with the first-mentioned person passing to the last.
Within each pair and object, both arms see the same multiset of
targets. Only the assignment differs. No observed future, parser or
candidate enters the predictor at lookup. The selected address opens
the original text through its original message. A cached key costs
1,024 bytes in addition to the 1,024-byte detail. It can be recomputed.

## What changed

Each of 527 complete pair–object groups contributes both directions,
four templates and two types of match. These are strict wins.
There were no ties and the rates for getting both directions right
were identical to the individual rates. The same result held for
every source template and for raw cosines.

| Query order | Comparisons | Frozen | Order | Consequence |
|---|---:|---:|---:|---:|
| Same | 4,216 | 100% | 100% | 100% |
| Opposite | 4,216 | 0% | 0% | 100% |

The paired 95% bootstrap interval for the opposite-order improvement
was [100, 100] percentage points over Order and [0, 0] for same
order. For Consequence the near-minus-far difference in correctly
unpacked events was 100 points in both strata, with both bounds 100.
This clears the 60% retrieval, positive decoded advantage and ten-point
paired gates. All 66 actor pairs had the same outcome, so the 5,000
resamples cannot express uncertainty about new grammar or seeds.

A match could have depended only on who got the object. To test
that shortcut, change just one participant or the object in a
distractor. Use every alternative for each complete query. Of 8,432
queries, 432 lacked at least one required alternative after an F260
group was removed for overlap. The other 8,000 had ten choices per
actor and seven other objects.

| Key | Donor changed | Recipient changed | Object changed |
|---|---:|---:|---:|
| Order | 75.99% | 75.44% | 100% |
| Consequence | 100% | 100% | 100% |

Each map produced 4,216 distinct keys. Effective rank was 18.99 for
Order and 18.83 for Consequence. Each decoded its own assigned future
exactly on all 4,216 clauses, including both actors in all four
templates. Against the actual return Order got 50% exactly and
87.5% of tokens. The control did learn its assigned rule.

## Scope and checks

The fit used 9,216 training and 3,072 validation clauses with disjoint
partner pairs. Neither inputs nor futures had exact literal overlaps
in the three open F146 streams. Report pairings were unseen by the
new maps. Individual names, verbs, objects and templates were
familiar. Both 525,312-parameter maps started alike and received
identical batches for 2,000 AdamW updates at 0.001, seed 2651. Opposite
order validation for Consequence went from 0% to 0.72% at 100 and 100%
at 500 and 2,000. Order stayed at zero and passed the same-order
learning check. The 3090 was shared with F264.

All gates passed, including direct recovery of every oracle future.
Exchanging candidate keys changed all 8,432 addresses in each arm.
Exchanging details changed every output while keeping the addresses.
The frozen states, shuffled future check, fresh reload, independent
CPU count, eight local tests and both shared suites passed. The
closed exam stayed sealed.

This is **indirect supervision**. The simulator supplies a reliable
rule that a hand-written check of “to” and “from” could solve. It
shows why a different prediction target can make the same stored
detail easier to find. The next test should compare real subsequent
text with a shuffled future and test the resulting keys on new words.

## Reproduce

Use the [Makefile](Makefile), archived F257, F259 and F260 inputs
and the F146 open cache. The original run used PCI device 0,
PyTorch 2.10.0+cu128, NumPy 2.4.2 and tokenizers 0.22.2.

```sh
export CUDA_VISIBLE_DEVICES=0 CACHE=/tmp/tinystories-f146
export OUT=$(mktemp -d)
make test preflight
```

Check the setup against the [gates](../tasks/00253-subword-consequence.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
