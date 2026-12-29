# F158 · Names survive nearby, then vanish from the pooled readers' choices

**Negative · 29 December 2026** · [Registration](../tasks/00146-normalized-name.md) · [Protocol](../tasks/00140-story-name.md) · [Change a name in the viewer](/home/user/data/research/llm-fundamentals/exp_00158/001_names/comparison.html) · [Independent audit](/home/user/data/research/llm-fundamentals/exp_00158/001_names/verified.json)

**In 128 distant cases per start, neither pooled reader chose both
possible names correctly in a single case.** With full attention,
Dense did so in 52 and 63 cases, Exact in 41 and 44. In the
256–511 byte group Dense did so in 107 and 116 cases while Tree
managed six and four. This is the same Tree that led Dense in
average byte prediction in [F156](../00156-story-normalized/README.md).

## Why ordinary name accuracy can mislead

In a held-out story with two mentions of Lily, change just the
first mention to Lucy. In each version, stop before the second
mention. Score the probabilities of **the complete name** Lily
and the complete name Lucy. A reader must prefer Lily in the
Lily version and Lucy in the Lucy version to earn a point. It
gets zero for always preferring the more typical name.

For example, Cross scored 84–86% on the original distant versions.
Once both alternatives counted equally, accuracy fell to exactly
50%. It could often guess the usual name even when changing that
name had almost no effect on the next choice. This is a forced
choice between two candidates. It does not test spontaneous
generation of the name.

## All 512 paired cases

The four distance columns count correct pairs out of 128,
grouped by intervening bytes. Remaining columns describe just
the 640+ group. Balanced scores both variants. Original scores
the source variant. Median bits is half the shift in the base-two
log odds of the two names when the earlier mention changes.
Positive counts shifts toward the supplied name out of 128.
Erased zeroes the pooled summaries at every layer.

| Reader | 0–127 | 128–255 | 256–511 | 640+ | Balanced | Original | Median bits | Positive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense-1461 | 128 | 123 | 107 | 52 | 70.31% | 92.19% | 2.34588 | 128 |
| Cross-1461 | 128 | 105 | 7 | 0 | 50.00% | 84.38% | 0.00079 | 98 |
| CrossErased-1461 | 128 | 105 | 7 | 0 | 50.00% | 84.38% | 0.00000 | 0 |
| Tree-1461 | 128 | 107 | 6 | 0 | 50.00% | 82.03% | 0.00083 | 120 |
| TreeErased-1461 | 128 | 107 | 6 | 0 | 50.00% | 82.03% | 0.00000 | 0 |
| Exact-1461 | 128 | 120 | 98 | 41 | 66.02% | 92.97% | 1.58681 | 128 |
| Dense-1462 | 127 | 123 | 116 | 63 | 74.61% | 94.53% | 3.13814 | 128 |
| Cross-1462 | 128 | 104 | 3 | 0 | 50.00% | 85.94% | 0.00048 | 94 |
| CrossErased-1462 | 128 | 104 | 3 | 0 | 50.00% | 85.94% | 0.00000 | 0 |
| Tree-1462 | 128 | 106 | 4 | 0 | 50.00% | 86.72% | 0.00129 | 122 |
| TreeErased-1462 | 128 | 106 | 4 | 0 | 50.00% | 85.16% | 0.00000 | 0 |
| Exact-1462 | 128 | 120 | 101 | 44 | 67.19% | 89.84% | 1.40726 | 128 |

## Decision

Cross missed the target of 64 correct distant pairs on each start
and had zero gain in correct pairs over erasure. Tree had no correct
distant pairs either. The nonzero influence distinguished matching
names from erased history on many prefixes. It was usually too
small to overcome the model's preference for one candidate.

Using 5,000 paired resamples of stories within the far stratum
(seed 152), Exact led Cross on both-correct by 32.0 percentage
points [24.2, 40.6] and 34.4 [25.8, 43.0]. The Cross gain over
erasure was 0 [0, 0] on both starts. Its median influence gains
had intervals of [0.00058, 0.00120] and [0.00039, 0.00065] bits.
An interval from resampling a set with no successes cannot establish
a population probability of zero.

Neither full reader cleared 64 on both starts. The registered
criterion for attributing a deficit to restricted attention therefore
also failed, despite the large observed gaps. Do not treat this test
as evidence that every sparse design must fail. The same stories
repeat across readers and training starts. Different distance groups
contain different stories. Measured influence concerns one precise
name intervention within 2,048 bytes.

## Verification and reproduction

Freeze all eight normalized F156 checkpoints. Both starts passed the
training criterion for every included architecture. Local and Small
had no eligible fits. Keep the [F152](../00152-story-name/README.md)
held-out data01 documents and fixed name pairs. The prior scripts
reproduced the 512 prefixes and 32 separate nearby pilot prefixes.
All four primary checkpoints chose both names correctly on all 32
pilot cases. Perfect, reversed and fixed-prior controls scored
100%, 0% and 50% balanced accuracy. Future edits left prefix scores
unchanged. Every far pair had identical candidate scores across earlier names with
the summaries erased. Changed spans were verified byte for byte.

The independent implementation checked model identities, FP64
direct and sequential controls, and recomputed the complete paired
scores and decisions. Use the [normalized adapter](../dev/normalized_name.py)
with the [Makefile](Makefile) and an archived F156 on one 4090.
Keep TF32 off. Verify the pilot before running the full comparison.
The closed exam remained sealed.

```sh
export OUT=/tmp/rebuild-f158/001_names CUDA_VISIBLE_DEVICES=1
make -C ../dev test_all
make preflight audit_pilot
make run verify page
make -C ../dev test_all
```

Next, preserve a few exact older keys and values alongside the
averages. Compare with equally many randomly chosen exact positions
using the same paired-name test, byte loss and full update time.
