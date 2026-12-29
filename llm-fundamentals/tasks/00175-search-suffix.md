# F187 · How far back should a more expensive read begin?

**29 December 2026** · [F186](../00186-search-lookup/README.md)

When exact attention at the last row cannot recover the answer,
which earlier states matter? Start with the same cached sparse
prefix as F186, all four layers. Restore ordinary causal attention
on the final 1, 2, 4, 8, 16, 32, 128, 512, 1024 or all 2048
positions. Recompute the restored positions at every layer and
replace their keys and values, without looking forward. The
two-byte version includes both question bytes. As a control with
two exact queries use the last byte and the one two steps earlier
instead of the @ just before it. Use native Full as the endpoint.

Check both frozen one-byte F185 readers and both F186 sets.
Report accuracy by band, paired complete groups and answer changes.
Keep the 116/128 per band and 72/96 group gate. Call the mechanism
promising if a common contiguous suffix of at most 32 meets both
on all four probes. If only one start does so, inconclusive.
Identify the shortest tested suffix that qualifies and check
whether later increases regress. Count restored query-key pairs
per head per layer above a precomputed sparse pass. This is an
upper-level work count. Avoid latency claims.

Test a simple secondary budget controller. Start at one, retry
with two, 32, then 2048 if the current maximum over the 256-way
softmax is below 0.99. Charge all retries. Compare a fixed suffix
and 500 random reassignments of the same paid depths. For the
random diagnostic, shuffle within one start and probe across
rows with seed 187. This uses the overall mix of depths in
retrospect and is not a deployable rule. Measure missed confident
errors, work, individual and complete-group outcomes. Do not
tune the threshold after seeing results.

Before measuring, verify prior records and F185 identities, match
F186 one-row and dense endpoints on validation data, compare the
suffix operator with a separate masked reference and check future
edit invariance inside the recomputed suffix plus edit sensitivity.
Require all endpoint predictions to reproduce F186 in the report.
Stop after failed checks, nonfinite outputs or 12 minutes compute.
No training or closed exam.
