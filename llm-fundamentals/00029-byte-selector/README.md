# F00029 · Can a byte table replace the second forecast?

**Complete · 2026-12-27** · Source `exp/00029` · [Plan](../tasks/00016-byte-selector.md) · [Selector](../dev/byte_selector.py) · [Tests](../dev/test_byte_selector.py) · [Makefile](Makefile)

**Long visits gave away the source even with letter identity removed.** On the individual-unit
pair at 512 bytes, the layout rule chose the matching model on 92.5% and 92.3% of targets.
It passed the quality gate and used an estimated 1.33 and 1.34 Transformer input positions
per byte, including context rebuilds. Its prediction cost exceeded exact hard selection by
0.056 and 0.057 bits per byte (BPB), missing the separate 0.03 tolerance. On short visits
it was both more expensive and less accurate than a fixed equal mixture.

[Inspect every switch](/home/user/data/research/llm-fundamentals/exp_00029/comparison.html) · [Scores and repeat audit](/home/user/data/research/llm-fundamentals/exp_00029/summary.json)

## What can a selector read?

Use [F00025](../00025-two-paths/README.md)'s frozen Shakespeare and later TinyStories
snapshots, cached per-target losses and eight streams per pair. Count adjacent bytes
on the actual [F00022](../00022-tiny-experts/README.md) training blocks, including
their first input and repeated presentations. This gives 3,145,728 Shakespeare and
4,194,304 story transitions. Keep separate counts for the two training phases.
Add one to each possible successor count and normalize each row.

- **Full** uses all 256 bytes.
- **Layout** reduces every ASCII lowercase letter to one symbol and every uppercase
  letter to another. Spacing, punctuation, case and the other byte values remain.
- **Letters** folds case and uses only adjacent ASCII letters, with 26 possible
  successors. Other pairs supply no evidence. The transition clock still advances.

Start at half and choose the larger prior, breaking ties toward Shakespeare. Only after
the target arrives do we update the two probabilities with its table likelihoods.
Transfer 1/256 of each resulting probability to the other side for the next target.
Use a newline as the first input, with no source resets. The networks always read
the original bytes. The selector never sees labels, durations or Transformer losses.
The source diagnostic alone uses labels to choose. It can lose to a mixture.

## Results by visit length

Each mixed stream contains the same 32,768 targets per corpus. A starts with Shakespeare,
B with stories. Paired visits draw between half and 1.5 times the stated scale.
The last pair can be shorter to use the remaining targets.
All entries are BPB, lower is better. Exact hard and exact mix need both Transformers'
likelihoods on every target. Half averages both predicted distributions equally.

| Pair | Scale · first | Full | Layout | Letters | Exact hard | Exact mix | Half | Source |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Individuals | 32 · A | 2.9425 | 3.1151 | 3.1890 | 2.7806 | 2.6524 | 2.6953 | 2.5673 |
| Individuals | 32 · B | 2.9406 | 3.1011 | 3.1666 | 2.7787 | 2.6492 | 2.6908 | 2.5597 |
| Individuals | 128 · A | 2.3340 | 2.4573 | 2.5465 | 2.2617 | 2.2032 | 2.3846 | 2.1796 |
| Individuals | 128 · B | 2.3333 | 2.4579 | 2.5448 | 2.2652 | 2.2064 | 2.3845 | 2.1825 |
| Individuals | 512 · A | 2.1459 | 2.1680 | 2.2451 | 2.1121 | 2.0761 | 2.2980 | 2.0708 |
| Individuals | 512 · B | 2.1488 | 2.1717 | 2.2441 | 2.1144 | 2.0768 | 2.2985 | 2.0707 |
| Dense | 512 · A | 2.2222 | 2.2429 | 2.3197 | 2.2001 | 2.1512 | 2.3663 | 2.1483 |
| Dense | 512 · B | 2.2230 | 2.2470 | 2.3186 | 2.1993 | 2.1527 | 2.3680 | 2.1480 |

At 512 the quality gate requires a gain of at least 0.05 over Half overall and a cost
of at most 0.15 above Source on each corpus, in both orders. Full and Layout passed on
both pairs. Letters missed on both. For Individuals, the worst per-corpus excesses were
0.0857, 0.1021 and 0.1780 respectively. Only Dense Full came within 0.03 of Exact hard
in both orders. Individuals Full missed narrowly at +0.0338 and +0.0344.

## Why one forecast can still cost two

With a single live cache, switching at zero-based position j in a 128-byte context
requires rebuilding j positions from observed inputs. We sum those extra positions
and add one requested position per target. This counts Transformer inputs, leaving out
table lookups, cache movement and batching. It does not measure runtime. Exact rules
keep both models current at two positions per byte.

| Typical bytes | Full · A / B | Layout · A / B | Letters · A / B | Source · A / B |
|---|---:|---:|---:|---:|
| 32 | 3.754 / 3.950 | 2.385 / 2.383 | 3.336 / 3.370 | 2.978 / 2.978 |
| 128 | 2.469 / 2.487 | 1.769 / 1.782 | 2.735 / 2.667 | 1.509 / 1.509 |
| 512 | 1.976 / 2.022 | 1.334 / 1.338 | 2.170 / 2.088 | 1.131 / 1.131 |

The cheap choices are identical across model pairs. At 512 · A, Layout changed 333
times inside visits, Full 1,021. Layout was slow to catch a new source. At offsets
8–15 it matched only 27.4%, versus 48.0% for Full and 72.9% for Individuals Exact hard.
At offsets 32+ all three exceeded 96%. On uninterrupted Shakespeare and stories,
Individuals Layout scored 2.6342 and 1.4957 BPB. The viewer includes all other controls.

## Repeated story openings

Training and validation occupy separate positions. A search for **all** common contiguous
passages of at least 128 bytes, including unaligned ones, found 119 maximal matches
between the complete stories training shard and the F00025 slice. They cover 905 unique
story bytes across six ranges. One entire sampled 128-target block recurs. Shakespeare
had no matches. The [audit](../dev/byte_selector.py) uses 64-byte anchors and extends
each match in both directions. The zero-based, end-exclusive ranges within the fresh
story slice are `[529,659)`, `[7777,7931)`, `[8577,8750)`, `[11505,11648)`, `[21687,21863)`
and `[28916,29045)`. Add 65,537 to index the joined data00 story bytes.

For a sensitivity check, remove all 905 story positions from each mean. Keep the entire
stream, contexts, filter updates and predictions intact. The resulting overall means
weight 32,768 Shakespeare and 31,863 story targets. Some matches are outside sampled
blocks. This conservative exclusion does not remove their influence as earlier context.

| Individuals · 512 | A · all | A · excluded | B · all | B · excluded |
|---|---:|---:|---:|---:|
| Exact mix | 2.0761 | 2.0957 | 2.0768 | 2.0967 |
| Exact hard | 2.1121 | 2.1322 | 2.1144 | 2.1348 |
| Source | 2.0708 | 2.0904 | 2.0707 | 2.0907 |
| Half | 2.2980 | 2.3137 | 2.2985 | 2.3142 |
| Recent 16 | 2.1261 | 2.1462 | 2.1284 | 2.1490 |
| Full | 2.1459 | 2.1663 | 2.1488 | 2.1695 |
| Layout | 2.1680 | 2.1877 | 2.1717 | 2.1917 |
| Letters | 2.2451 | 2.2662 | 2.2441 | 2.2649 |

F00025 Exact mix still passed with gains of 0.2180 and 0.2175 over Half and a worst
per-corpus gap of 0.0061 to Source. All overall quality and closeness decisions held
on both families. Individuals Letters now missed the Half margin as well as the Source
limit. The viewer toggles exclusion for every rule.

## Checks and limits

Run `make test run verify page OUT=/tmp/selector29` here with the fundamentals venv,
the F00022 and F00025 archives and F00022's raw texts. CPU only. Twelve tests passed.
We checked the input checksums, training order, every F00025 score and the selector
prefix property. A separate count and scalar probability recursion reproduced the priors
and choices. An independent odds-based audit checked all 2,752,512 routed forecasts,
the context cost, both sets of means and all 119 matches.

This is one seed on previously studied streams with known training phases. Layout's
success shows that surface cues suffice here. It leaves open which cues the Transformers
use. Before treating routing as evidence of learned specialization, test two sources with
similar formatting and include splices where the true source stays the same.
