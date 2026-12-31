# F585 · Timing real refusals under a frozen local alarm

[F582](../00582-recsa-changeprice/README.md)'s Peak and Detect
used about 20% of Original's calls on Intact. How much time did
they save when all local forecasts still run?

Take 64 of [F579](../00579-recsa-permute/README.md)'s 1,536 open
windows without replacement, seed 5851. Keep all 16 decision
points and all 512 predictions for Intact and Interrupted.
These are existing open measurements. No fitting, new thresholds,
closed data or quality inference. Verify the unaltered F582 fit.

Build the actual 1,024-entry Group trees once per history from
the frozen locator. Time this separately. Replay offline batches
with teacher forcing and the same causal information boundaries
as F579. Time the common part once per round for all policies.
Generate the local 32, 96 and 512 forecasts, visible costs, copy
votes and Anchor. Then for each of Original, Peak, Detect and
Never, charge its live alarm, compaction, issued query encodings,
beam search, remote reader and final mixing. Process only admitted
remote calls. Round up batches using dummy rows as needed to
match original kernels. Count both useful and padded work. Never
must skip remote work completely.

One CPU thread, RTX 4090, warmup then eight rounds rotating
policy order. Check device exclusivity at round boundaries.
Primary Detect must take at most .95 times Original on Intact
and at most 1.02 times Original on Interrupted using the median
paired time including local work. Test Peak separately by the
same rule. Give timing ranges, calls, incremental costs and
cold construction cost. Report miss as a negative result.
This is offline batch throughput with known past observations.
It does not measure interactive latency or online index updates.

Block if any issued address or call differs, local prices or
issued Tree prices or any blended target deviates from the
references by over 2 × 10⁻¹¹ bits, or interference is detected.
Before admission replay real histories in each variant, poison
unused rows and perturb later evidence to check causality.
Repeat the deterministic path in a fresh process. Audit decisions,
masked work, hashes, forecast anchors and timing ratios on CPU
using the original clock readings.
