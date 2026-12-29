# F195 · Does the original 8K Tree remember a changed name?

**29 December 2026** · [Study](../../TREE_RESEARCH.md) · [F161](../00161-tree-long/README.md)
· [F158](../00158-normalized-name/README.md)

Measure how often a frozen reader follows both possible names
at their second mention. Copy the F158 open selection and scoring,
changing only the checkpoints and declared capacity. Test both
F157 Dense and F161 Tree starts, with all original normalization
hooks. Include Tree with the remote summaries zeroed. Never drop
empty slots or change the capacity. Evaluate 512 pairs in four
groups of 128, plus the original independent 32 near cases.
These stories fit in 2,048 bytes. The 8,192-byte capacity changes
the models and the number of empty slots. It does not lengthen
the gaps. These cases have been used before.

## Admission

Check source, selection, checkpoint and input hashes. Rebuild
each byte edit independently. Test correct, reversed and prior-only
scores. Require 75% balanced accuracy on the near pilot in every
intact model. Check causal target changes and padding. Cross-check
the scores with independent FP64 log normalization. Re-evaluate
the Dense medium pairs first and require at least 80 of 128 on
each start before interpreting any Tree contrast. Stop on a failed
prerequisite, nonfinite scores or 15 minutes of evaluation per
command. Run with FP32 weights on the 4090. No training.

## Decision

Primary gap 256–511 intervening bytes. For each start require
at least 80% of the corresponding Dense count of pairs won
in both contexts, positive median improvement of the supplied
name's log odds over the alternative across the two contexts,
and a strictly positive lower 95% paired bootstrap limit on the
fractional gain in both-correct over erasing Tree summaries.
Use 5,000 paired story draws with seed 195. Pass both starts.
Report the 640+ group descriptively, including the erased path
where no influence should remain. Recheck all candidate scores
and their direction independently. Never open the closed exam.
