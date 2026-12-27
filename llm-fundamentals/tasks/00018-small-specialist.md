# 00018 · Do we need the big network to learn the second skill?

**2026-12-27** · [F00031](../00031-small-specialist/README.md)

The rank-11 change added 100,320 weights to a Transformer with 1,022,976 frozen weights.
On the first three story training lengths it fell further behind a full update with time.
What if the same number of private weights made a complete second Transformer?

Keep the old model for Shakespeare. Give stories a byte Transformer with width 64, two
causal layers, two heads per layer, inner width 160, 128 positions, tied byte embedding
and conventional dense GELU blocks. Train it from scratch on the F00022 story batches.
One seed, 2701. Keep the F00027 optimizer and learning rate. Compare against the private
rank-11 path and restarted full control at 2,048, 4,096 and 8,192 updates. Both complete
models remain active in the mixed-stream test, without labels. Compare standalone and
mixed losses. This comparison tests a design within a budget, not a pure architecture
or pretraining effect. Include all additional parameters.

Stop on a nonfinite loss or over 3 story bits per byte (BPB) after 512 updates. Stop at
2,048 or 4,096 if the fresh small model trails rank 11 by more than 0.10 story BPB.
Continue to 8,192 if eligible, using the exact same prefixes. A useful storage alternative
should save at least 0.05 BPB on stories versus rank 11 and retain mixed Shakespeare within
0.03 BPB of the old model in both orders at typical length 512. Report the stricter F00027
gate too, including standalone and mixed story costs within 0.15 BPB of full at equal steps.
Keep an additional score excluding the repeated passages found in F00030. These are reused
development probes, not a new unseen evaluation. No sampling, distillation or replay.
