# 00023 · Keep a running average as the memory

**2026-12-27** · [F00036](../00036-average-on-alarm/README.md)

F00035 detected both major switches in time. Periodic checkpoints still missed the
quality limit on Shakespeare. Is a continuously refreshed slow copy useful here?

## Change only the copy

Keep F00035's two alarm signals, first crossing, training examples, optimizer and model.
Use one exponential moving average of the live weights, starting at the initial model.
After each live update move the copy toward those weights at a fixed rate corresponding
to a half-life of 32 updates. Freeze the average as soon as the first alarm fires, including
the triggering update. The saved version can include a few updates on the new source.
There is no teacher loss, no replay and no source input to the detector.

Rerun exactly the necessary prefixes, verifying the sequence of recorded losses, exact
model hashes at common milestones and the saved averages. Reuse the final F00035
weights for evaluation since the average has no path back into training. For streams
without any alarm verify the recorded scalar series and leave their choice unchanged.
Measure mixed forecasts with the same filter at 512 bytes, fixed training and evaluation
orders and the same final controls. No tuning of the half-life. Abort on any disagreement.

## Decision

As in F00035, require silent uninterrupted controls, first alarm within eight new
updates for S/G in both orders and a cost at most 0.03 BPB above the exact switch
snapshot on each source in both 512-byte test orders. Use the same tie-break among
qualifying alarms. Report the story-only cases separately. Passing on this one switch
timing warrants a stress test with less evidence per update and varied switch phase.
