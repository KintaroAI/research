# 00009 · How small can a language expert be?

**2026-12-27** · [F00022](../00022-tiny-experts/README.md) · One-seed feasibility test

## Why start here?

Compare different group sizes before building 20,000 separate networks. At a fixed total and active
width, a change in the amount of old language lost could come from which hidden units move together.
The existing [held-out evaluation](../00016-held-out-domain-perplexity/README.md) measured a large
domain gap. It could not measure forgetting because the model had no Shakespeare training history.

## Design before training

Use a small 3-block causal byte Transformer with shared input, attention, output and two ordinary
feedforward blocks. In the middle block partition the same 2,000 hidden units into groups of 100, 10
or 1. On each byte rank groups by mean squared GELU response, retaining 2, 20 or 200 respectively.
Normalize the retained responses to unit RMS over the 200 active units. Use the same weight tensors
and initial values across groupings. No auxiliary routing loss, domain ID, replay or teacher.
This is a dense implementation of masked activations. Compute and score all candidates and allow
Adam momentum to persist. Zeroed responses do not ensure that the corresponding weights stay fixed.
Run a 200-unit dense reference with the same normalization. Compare also a new dense model on stories alone.

Train on the first 90% of the tracked Tiny Shakespeare text. For stories take stripped UTF-8 from
data02.json with two newlines between stories. Reserve the end of Shakespeare and data00.json for
separate fixed 65,536-target validation probes. No held-out byte appears in the training slices by
position. Use randomly permuted, non-overlapping 128-target blocks in batches of 16, seed 2701.
Allow one shared boundary byte between adjacent blocks for next-byte prediction. Give all arms
identical examples in the same order. No story examples before the switch. Keep AdamW state across
the switch, learning rate 0.001 with 64-step initial warmup, no dropout, weight decay zero, gradient
norm clip 1. Train 1,536 updates on Shakespeare then 2,048 on stories. No buffer after the switch.

## Decision rules

- Verify the synthetic forward masks, gradient, causality, splits, identical routed starting weights
  and sampler before training. Stop on nonfinite loss, invalid routing or data overlap.
- Check both corpora at the start, steps 64, 256, 768 and 1,536 in the first stage and after 1,
  8, 32, 128, 512 and 2,048 updates in the second. Stop an arm if its current domain is above
  5.5 bits per byte at 256 Shakespeare or 512 story updates. A failed arm is a result.
- Treat final Shakespeare above 3.5 bits per byte before the switch as insufficient acquisition.
  Do not count failure to acquire as retention. Log the old score immediately before the switch
  and its increase afterward. Record story performance, top-1 byte accuracy, actual speed and
  traffic by group. Evaluate original routes separately on a fixed subset of Shakespeare at the
  end. Original routes are diagnostic only.
- Prefer a grouping only if it improves the final old score by at least 0.05 bits per byte without
  worsening the new one by more than 0.02 against the other grouping. A smaller gap is inconclusive
  on one run. If every routed arm fails acquisition, repair the setup before scaling. If both
  endpoints acquire, run the corresponding 20,000-unit check separately. Do not infer text
  coherence, statistical significance or real sparse-kernel speed from these probes.
