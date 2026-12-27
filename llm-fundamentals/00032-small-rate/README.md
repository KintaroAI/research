# F00032 · Can the small specialist learn faster?

**Stopped at 2,048 updates · 2026-12-27** · [Plan](../tasks/00019-small-rate.md) · [Model](../dev/small_specialist.py) · [Rate](../dev/small_rate.py) · [Makefile](Makefile)

**Tripling the peak learning rate cleared the first check.** The independent specialist
then fell 0.1861 bits per byte behind rank 11 at 2,048 updates. That exceeded the 0.10
stop threshold, so we did not run the two later checkpoints.

[Compare training curves](/home/user/data/research/llm-fundamentals/exp_00032/comparison.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00032/summary.json)

## First check

Repeat [F00031](../00031-small-specialist/README.md) from the same random initialization.
The two-layer, 99,392-weight story specialist uses the same examples, warmup and optimizer.
Only the peak learning rate changes from 0.001 to 0.003. The story probe is the same
65,536 held-out bytes. Lower bits per byte (BPB) is better.

| Updates | 0.001 | 0.003 |
|---|---:|---:|
| 0 | 8.0087 | 8.0087 |
| 1 | 8.0044 | 7.9956 |
| 8 | 7.8318 | 7.4657 |
| 32 | 6.4179 | 4.9012 |
| 128 | 3.6094 | 3.4335 |
| 512 | 3.0475 | 2.6990 |
| 2,048 | Stopped | 1.9764 |

## At 2,048 updates

The [rank-11 path](../00028-private-embedding/README.md) uses 100,320 new parameters and
a frozen Transformer already trained on Shakespeare. It reached 1.7904 BPB. A restarted
full copy reached 1.5170. A whole small specialist at this rate therefore bought less
story skill than adapting the existing Transformer for roughly the same additional storage.
The small network starts without pretraining and can run more cheaply on its own. The
comparison does not isolate pretraining and neither run measured an inference speedup.

Combining the two independent models using the same [causal rule](../00025-two-paths/README.md)
cost at most 0.0107 BPB on Shakespeare relative to the unchanged old model at 512-byte visits.
Stories cost up to 0.4303 BPB against the full-copy mixture. Excluding the repeated passages
identified in [F00030](../00030-time-or-size/README.md) changed the standalone gap against
rank 11 from 0.1861 to 0.1867. The stricter quality target also failed.

## Verification and limits

Use the same data and archives as F00031, plus the F00031 archive. Run
`make test run verify page OUT=/tmp/rate32` here. We checked the starting weight and stream
digests, all seven checkpoints and both the full and filtered scores. The original run stopped
at 512, so its later scores remain unknown. This single seed concludes the rate screen.
