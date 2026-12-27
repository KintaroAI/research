# F00028 · Can we afford a private byte embedding?

**Complete · 2026-12-27** · [Plan](../tasks/00015-private-embedding.md) · [Training](../dev/private_embedding.py) · [Branch code](../dev/private_path.py) · [Tests](../dev/test_private_embedding.py) · [Makefile](Makefile)

**A private embedding helped, but a slightly larger change to the block projections did
better.** Both missed the story quality target. The old model still predicted Shakespeare
well when combined with any of the three new paths.

[Explore the curves](/home/user/data/research/llm-fundamentals/exp_00028/comparison.html) · [All scores](/home/user/data/research/llm-fundamentals/exp_00028/summary.json)

## Where the extra weights went

Keep the same frozen 1,022,976-parameter Shakespeare model and train a private branch on
the 2,048 story batches from [F00027](../00027-private-path/README.md). The two rank-7
branches began with identical predictions and weights. One could update its own copy of
the 256 × 128 byte embedding shared between reading and writing. The other used the fixed
original. Positions always stayed fixed. The rank-11 comparison instead spent a similar
budget on the matrices applied to the block projections. It used 3,712 more parameters than
rank 7 with private byte vectors. Each arm cleared the 512-step learning check.

## Which choice predicted better?

Lower bits per byte (BPB) is better. These are the final new paths on their own.
The unchanged original path still scored 2.4344 BPB on Shakespeare.

| New path | Additional weights | Share | Shakespeare | TinyStories | Story deficit to full |
|---|---:|---:|---:|---:|---:|
| Full copy from F00027 | 1,022,976 | 100% | 4.3153 | 1.5170 | 0 |
| Rank 7 | 63,840 | 6.2% | 3.3714 | 1.8665 | 0.3495 |
| Rank 7 plus embedding | 96,608 | 9.4% | 3.6784 | 1.8018 | 0.2849 |
| Rank 11 | 100,320 | 9.8% | 3.4476 | 1.7904 | 0.2734 |

The extra byte vectors improved story prediction by 0.0647 BPB over rank 7 with fixed
embeddings. They also worsened the changed path's own Shakespeare by 0.3070. Rank 11
beat the extra vectors by 0.0115 on stories. These small differences are from one seed.

## Use the old and new paths together

The [two-probability filter](../00025-two-paths/README.md) used prior errors without the
source labels. It scored both forecasts on each byte. Here are the costs over 512-byte
visits, taking the worse **difference** of the two starting orders per column.

| New path | Shakespeare penalty vs old ≤0.03 | Story penalty vs full pair ≤0.15 |
|---|---:|---:|
| Rank 7 | 0.0066 | 0.3289 |
| Rank 7 plus embedding | 0.0091 | 0.2745 |
| Rank 11 | 0.0069 | 0.2533 |

All three fit the storage budget. All missed the 0.15 story limit both alone and in the
mixture. These tests supply the story-training boundary, reuse development probes and
measure neither an unseen third domain nor the cost of finding the right time to branch.

## Verification and next step

From this directory run `make test run verify page OUT=/tmp/embed28` with the F00022
and F00027 archives and the same training corpus. The reference was loaded and rescored,
including all mixed streams. Seven unit tests passed. We reloaded each private checkpoint
over the frozen parent, confirmed that only the intended parameters changed, checked
the recorded block losses and reproduced the mixed forecasts and decisions.

Next, continue rank 11 and the full copy at identical update counts with their optimizer
state intact. Stop if the story gap stops closing.

### Follow-up check

[The F00030 audit](../00030-time-or-size/README.md#duplicate-passages) removed targets
within passages of at least 128 bytes also present in the training shards. All branch
quality and cost decisions held. The main tables above keep the original scores.
