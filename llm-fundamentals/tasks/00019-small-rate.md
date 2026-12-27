# 00019 · Was the small Transformer simply learning too slowly?

**2026-12-27** · [F00032](../00032-small-rate/README.md)

F00031 stopped at 3.0475 story BPB, missing the initial 3.0 limit by 0.0475. Compare one
larger learning rate for its small, cold, 99,392-parameter Transformer. Keep the same seed,
starting weights, batch order, 64-step warmup and [entire earlier protocol](00018-small-specialist.md).
Triple the peak rate from 0.001 to 0.003. Keep all limits, including the acquisition check
at 512, the catch-up checks against rank 11 at 2,048 and 4,096, the final 8,192 cap and the
mixed-stream comparisons once the model passes its first check. Compare the original rate
only through its stopping point. No further rate search on this probe if these fail.
