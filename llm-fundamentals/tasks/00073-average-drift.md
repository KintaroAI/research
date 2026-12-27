# 00073 · How much did the average itself forget?

**2026-12-27** · [F00086](../00086-average-drift/README.md)

The slow averages in the first [F00078](../00078-slower-average/README.md)
runs beat the single learner from before the change. They may already
have been better before seeing any new text. The comparison against
Live can hide loss of the earlier skill inside Saved.

## Inspect the same training paths

After full verification of F00078, reconstruct the original seed
2701 in SG and GS. Compute both the 32 and 128 update exponential
averages of one shared Live trajectory. Measure Live and each average
**individually** on the same four open passages at the last update
of the first source, then 16, 32, 64 and exactly the original alarm
delay into the second. Include an additional diagnostic at 128 with
the first learning rate unchanged to test the cost of waiting longer.
This final point is hypothetical. The two trained pairs branched
earlier. Neither measurements nor expected timing alter training.
No replay, no text ID as learner input and no new hyperparameter fits.

Verify the Live losses, parameters, optimizer, clock and both saved
models exactly against F00072 and F00078 through their common alarm.
Check the original probe scores against the archived measurements.
Stop for any mismatch or nonfinite result. Repeat both complete
trajectories and compare weights, optimizer and scores. Store a viewer
in which the reference changes between Live and the average itself.

## Questions and decisions

Report each old test separately in bits per character. Use positive
differences for damage. Decompose the slow average's advantage at
the alarm into its advantage before the change and the subsequent
difference in drift. Check the accounting identity. Report new test
gains as well. Do not interpret a smaller drift as a free improvement.

- Call an average stable until the alarm only if the loss on **each**
  old passage is at most 0.03 higher than that same average before the
  change, for both orders.
- Call the slower average more resistant if its own increase is at
  least 0.03 smaller than that of the faster average on every old test
  at the alarm. Report separately if it has a head start.
- Report the same comparisons at the hypothetical 128, with no
  influence on the primary result. Identify the first sampled crossing,
  if any. Discrete samples cannot bound unmeasured times.

One initial seed and the same texts that motivated the diagnostic.
This measures memory in an individual component before recruitment,
separately from subsequent specialization of the deployed pair.
