# F00030 · Can a smaller branch catch up with more training?

**Stopped at the planned check · 2026-12-27** · [Plan](../tasks/00017-time-or-size.md) · [Training](../dev/continue_private.py) · [Sensitivity audit](../dev/repeat_scores.py) · [Makefile](Makefile)

**The smaller path learned more, but the full copy improved faster.** The story deficit grew
from 0.2734 to 0.3663 bits per byte (BPB). We stopped both at 8,192 updates. A longer run
with this schedule has low priority. The old path was still available and useful.

[Compare the doublings](/home/user/data/research/llm-fundamentals/exp_00030/comparison.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00030/summary.json) · [Scores excluding repeated passages](/home/user/data/research/llm-fundamentals/exp_00030/sensitivity.json)

## What changed

Continue the best small branch from [F00028](../00028-private-embedding/README.md) by standalone
story BPB. It has 100,320 trainable parameters on top of 1,022,976 fixed ones. The
[F00027 full copy](../00027-private-path/README.md) updates all 1,022,976 weights. Restore their
optimizer moments and learning rates. Give both the same next story batches, preserving the
permutation from step 1. Every target block offset was unique. The 131,072 blocks contained
131,071 distinct target strings. The same 128-byte passage appeared naturally at different
positions in updates 2,194 and 2,962 for both models. Both branches can still read the unchanged
Shakespeare path, which alone scores 2.4344 BPB on the original Shakespeare probe.

## The cost of the smaller branch

Lower BPB is better. **Alone** reads the new path on either corpus. The final column gives
the larger of the two story penalties from mixed streams starting in either order. It compares
the [F00025 causal mixture](../00025-two-paths/README.md) using the private path to the same
mixture using the full copy. Both include the cost of switching.

| Updates | Stories alone, full | Stories alone, rank 11 | Deficit | Shakespeare alone, full | Shakespeare alone, rank 11 | Mixed story deficit at 512 |
|---|---:|---:|---:|---:|---:|---:|
| 2,048 | 1.5170 | 1.7904 | 0.2734 | 4.3153 | 3.4476 | 0.2533 |
| 4,096 | 1.3777 | 1.7024 | 0.3247 | 4.1652 | 3.5814 | 0.2971 |
| 8,192 | 1.2644 | 1.6307 | 0.3663 | 4.2515 | 3.8099 | 0.3424 |

At equal budgets the gap grew by another 0.0416 BPB in the last doubling. We required a decrease of at least
0.02 while above 0.15, starting with this check. We skipped 16,384 and 32,768.

In the two final 512-byte mixtures the rank-11 pair scored 2.6093 and 2.6116 BPB on Shakespeare.
Both were within 0.007 BPB of using only the original on the same bytes. Each scored both
paths continuously. The results support protecting an independent copy of old weights when
the training boundary is known. They leave open when to create a new path and how to update
it safely during switching.

## Duplicate passages

After [F00029's corpus audit](../00029-byte-selector/README.md) we repeated the scoring
for F00027, F00028 and F00030. Exclude every position in a substring of at least 128
consecutive bytes also found anywhere in the source training texts. This conservative
screen includes matches the sampler never used. It removed 781 of 65,536 fixed story targets
and 905 of 32,768 story targets in the mixed probe. No Shakespeare target met that criterion.
Previously observed bytes still affect subsequent predictions. This changes the reported
averages, leaving the model inputs and routing history intact.

The rank-11 story deficit became 0.2735, 0.3251 and 0.3672. Rank 32 still passed the earlier
quality check with a 0.1430 standalone gap and 0.1316 worst mixed gap. All smaller arms still
failed on stories. These results use one seed and shared development probes. There is no
claim of independent replication on a third corpus.

## Reproduction

Use the F00022, F00027 and F00028 archives with the same CUDA build and source text.
Run `make test run verify sensitivity page OUT=/tmp/long30` here. Ten tests passed.
For each continuation we cloned the state after one new step and compared the next
update including optimizer tensors. Both checkpoints of both arms reproduced all endpoint
scores, per-block losses and eight mixed or unmixed streams. Repeating the sensitivity audit
gave the same scores and exclusion ranges.
