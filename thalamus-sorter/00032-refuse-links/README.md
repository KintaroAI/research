# ts-00032 · Can a receiver refuse an unhelpful pair?

**Complete · 2026-12-27** · Source `exp/ts-00032` · [Plan](../tasks/00006-refuse-links.md) · [CPU model](../dev/refuse_links.py) · [Reproduce](Makefile)

**A local prediction check kept 124 of 128 real pairs and refused 126 of 128 false pairs**
across the two original tasks and both seeds. But a common rhythm made every one of 64
unrelated pairs look useful. All survived the check. When the rhythm disappeared, they
predicted only 63% correctly, about 12 percentage points below the receiver's constant guess.

[Inspect all 384 decisions](/home/user/data/research/thalamus-sorter/exp_00032/001_refuse_links/comparison.html)
· [Counts and criteria](/home/user/data/research/thalamus-sorter/exp_00032/001_refuse_links/summary.json)
· [Proposals and validation votes](/home/user/data/research/thalamus-sorter/exp_00032/001_refuse_links/evidence.json)

## What decides whether two senders stay connected?

[ts-00031](../00031-slow-decoys/README.md) ranked 64 potential senders by the signed
correlation of their change flags. Each of 32 receivers kept eight candidates, tried the
28 pairs and chose the four-entry majority table with the fewest training errors. The
receiver had to accept a pair even when its real parents were invisible.

Here the same receiver also learns its own most frequent bit from the first 512 observations.
It compares that constant with the winning pair on **128 more training observations**.
Both guesses stay fixed. Count +1 when the pair alone gets the answer right, −1 when the
constant alone succeeds and zero for ties. Keep the pair with a net score of at least four.
Otherwise use the constant. The cutoff is half the eight positive examples expected in
128 sparse AND rows. We fixed it before evaluation.

Both versions use the same proposed pairs. The receiver sees only the sender and output
histories, with no true wiring, rule or timing labels. All decisions on both seeds are final
before a separate random stream generates the 1,024 fair test rows per seed. Each condition
scores 32,768 predictions. No learning or switching occurs during the test.

## Results on new inputs

Paired entries give seeds 31001 and 31002. Coverage counts the receivers keeping a pair out
of 32. With visible parents, all 32 forced pairs were exact in every condition, so every
retained pair is also correct. With hidden parents every proposed link is false. The gated
scores include all fallback guesses. A dash means no pair survived.

| Task | Parents | Kept | Constant | Forced | Gated | Kept only |
|---|---|---:|---:|---:|---:|---:|
| Sparse AND | Visible | 32 / 28 | 75.10 / 75.10% | 100 / 100% | 100 / 96.96% | 100 / 100% |
| Sparse AND | Hidden | 0 / 0 | 75.43 / 75.46% | 74.08 / 75.46% | 75.43 / 75.46% | — / — |
| Changing XOR | Visible | 32 / 32 | 50.01 / 49.35% | 100 / 100% | 100 / 100% | 100 / 100% |
| Changing XOR | Hidden | 2 / 0 | 50.10 / 49.87% | 50.19 / 49.93% | 50.06 / 49.87% | 50.78% / — |
| Shared AND | Visible | 32 / 32 | 75.10 / 75.10% | 100 / 100% | 100 / 100% | 100 / 100% |
| Shared AND | Hidden | 32 / 32 | 75.43 / 75.46% | 62.80 / 63.04% | 62.80 / 63.04% | 62.80 / 63.04% |

**Original checks passed on both seeds.** These reuse the slow distractor training histories
of ts-00031. Every visible sparse AND input starts with a 25% chance of lighting. Changing
XOR alternates between 25% and 75%. Half the senders are unrelated and artificially slowed.
In each hidden control, a second ring generates the outputs independently under the same
input rates. The extra 128 rows follow the same design with fresh draws. Test inputs,
including those of any hidden ring, then become independent 50% bits.

- **A rare event can cost a real connection.** In sparse AND on seed 31002, receivers 11,
  13, 18 and 21 won only 2, 3, 3 and 3 times against the constant. They never lost. Their
  refusal cost 996 correct predictions on new inputs, or 3.04 percentage points. This left
  exactly the required 28 correct pairs. In visible XOR the minimum net win count was 37.
- **Chance can keep a false pair.** In hidden XOR on seed 31001, receivers 5 and 25 each
  won by six during validation. On test they lost 31 and gained 16 correct predictions
  respectively versus the constant. Across the original hidden controls, the gate changed
  all-receiver accuracy by −0.13 to +1.35 points versus forcing a pair.

## Why the shared rhythm fooled every receiver

**The shared-drive challenge failed on both seeds.** Every 16 observations, the chance
that each input lights changes between 1/8 and 7/8. There are no slowed decoys here. The
visible and hidden rings draw their bits independently conditional on that shared rate.
Visible parents still give exact predictions. With hidden parents every receiver also
learned an AND table, using two visible senders as clues to the shared rate.

If both proposed senders are on, the dense phase is 49 times as likely as the sparse one.
In that situation both hidden parents are on about 75% of the time. A visible pair doing
AND can therefore beat constant zero by about **25 net wins in 128 observations** despite
having no direct link. The measured range was +14 to +37. For example, seed 31002 receiver 1
won 43 times and lost 11. Later on fair inputs it made 629 correct predictions versus 788
for the constant. With independent fair bits the expected accuracy is 62.5% for the wrong
AND table and 75% for constant zero.

The [predeclared checks](../tasks/00006-refuse-links.md#decision-criteria) required refusing
at least 28 of the 32 hidden pairs and staying within two points of the constant for each
seed. Here the gate refused zero and fell more than 12 points below the constant. **Validation
under one shared condition tests usefulness in that condition.** It cannot establish a direct
dependency. Raising the threshold would also reject some genuine sparse AND pairs.

## Scope and next step

The gate costs 128 extra observations and two guesses per receiver on each. It saves no
candidate search or table fitting during discovery. This is a two-seed simulation with
shared test rows, dependent receivers and an intentionally strong common cause. The totals
describe this screen without implying independent statistical trials.

A useful follow-up would compare the proposed pair to a prediction based on overall input
activity. When that background already predicts the receiver, ask whether the two specific
senders contribute anything further. Test that distinction on both the common rhythm and
the rare events that already lose real connections here.

## Reproduction

From this directory, use Python 3.10 or newer with the standard library.

```bash
make test
make verify
make run OUT=/tmp/ts32-copy
make verify OUT=/tmp/ts32-copy
```

The default verification regenerates JSON, [interactive page](../dev/refuse_links.html.in)
and checksums in memory and compares each byte with
`~/data/research/thalamus-sorter/exp_00032/001_refuse_links/`. An
[independent check](../dev/check_refuse_links.py) recounts all 10,752 candidate tables,
49,152 validation votes and 393,216 deployed predictions. The [tests](../dev/test_refuse_links.py)
cover the matched histories, frozen proposals, threshold boundaries, coverage, cost and
the order of training and test generation. Plain `make run` chooses a new numbered directory.
