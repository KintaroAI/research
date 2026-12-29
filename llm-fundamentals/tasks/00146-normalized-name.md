# F158 · Name recall after normalized training

**29 December 2026** · [Paired intervention protocol](00140-story-name.md)

F154 lost the full reference at 30k updates, failing the stability
prerequisite for the original F152 reader. F152 stopped before any
model scoring. Use a separate study for the normalized F156 readers.
Require the same disjoint stories, split, 32 independent near cases,
counterfactual names, 512 test cases and all original controls and
thresholds. No additional fitting. Replace only the training study
and load the normalization from [F156](00144-story-normalized.md)
during both measurement and verification. Check the study identity,
source hash, verified schedule, configuration and checkpoint hashes.
Reproduce the numerical agreement of sequential, padded and direct
FP64 attention with normalization enabled. Use only the open data.

As in F152, stop if F156 fails on either primary pair or any one of
the four near pilot scores is below 75% accuracy. Filter optional
controls to complete, verified stable pairs. Record exclusions. For
each start at 640+ bytes, require both names to win in their own
contexts for at least 64 of the 128 cases, a positive median effect
and a positive lower limit of the 95% interval for the gain over
erasure. Require both starts. Retain F152's additional exact-attention
deficit rule. No claim about general memory from a single task.
