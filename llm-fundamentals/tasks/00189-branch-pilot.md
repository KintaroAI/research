# F201 · Can hierarchical exceptions learn ordinary text?

Use the five [deterministic readers](../00199-branch-replay/README.md)
on identical TinyStories bytes at width 256, four layers, 8,192 context
and two sequences per batch. Seed 1461, the F157 shuffle without replacement,
unmodified first 6,000 updates of the original 100,000 update schedule.
Keep the rest unused in case we continue. Use the same 4090 in sequence
Dense, Key, Tree, TreeRandom, Tree2. Report synchronized update seconds,
excluding evaluation and checkpoint saves. F199 guards against order effects.

Require the F157 corpus, rates, initial weights and draw order. Check prefix
causality on validation examples and compare the weights and optimizer
buffers after the 101st update against a separately restored step for
each reader. Verify byte scoring with a uniform-prediction control.
Inspect held validation bits per byte, accuracy and first 16 positions
of each block at steps 0, 500, 1,200, 3,000 and 6,000.
Recompute final scores on all validation rows from reloaded weights
with independent double precision scoring. Save moments and weights.

A feasible fit has finite losses, correct Adam counters, beats the
training bigram by 6k and stays within 0.15 bits of matched Dense.
Require each exception reader to sustain at least 1.25× Dense training
throughput for a speed claim. Stop on nonfinite values, invalid controls,
or 30 minutes per command. Carry viable comparisons forward. Defer
report-set and paired remote-name claims to a distinct longer run.
Early language scores are poor evidence of final memory quality.
