# 00097 · Can a sparse selector preserve skills during a long absence?

**28 December 2026** · [F109](../00109-long-absence/README.md) · [F107](../00107-learning-routes/README.md)

F107's Table 25 spent about 37% fewer prefix forecasts than Free
while both sources and spellings remained in practice. Keep the
selector fixed and expose the learners only to ordinary stories by
a different source. This should test how often a protected expert
takes an update for an unfamiliar skill and how expensive that is.
A simpler explanation for a loss is restricted access at test time.

## Arms and exposure

Start from the exact F107 final **Table** four children and their
optimizer clocks and moments in each older training order, SG and
GS, seed 2701. Start Free from that same state. No changes to the
table, thresholds, learning rates, candidate calls or AdamW rule.
At each excerpt use the first 32 observed targets to select among
the eligible children and score the next 96 before updating the
winner once on all 128. The available choices are all four in Free.
Table 25 considers the preferred two unless F102's lookup tables
give a close decision, then all four. No old training examples,
test feedback, source cues or labels reach the learner.

Use 65,536 fresh passages of 129 normalized characters from
GPT-3.5 TinyStories H in the local data04 and data05 shards.
Use one offset per distinct record, shuffle with seed 2941 and
reserve 512 other H excerpts. Reject repeated 48-character runs
between selected excerpts and against the training and probe
passages of F64, F101, F102 and F107. Retest the 2,560 unchanged
F107 open probes alongside H. Do not access the closed exam.
H is another story generator. This is transfer within a genre.
Do not assume its vocabulary is novel.

Report cumulative stream loss, prefix cost, update counts by child,
per-child loss, and frozen results for both test rules after 0, 64,
256, 1,024, 4,096, 16,384 and 65,536 updates. Test on identical
inputs without retraining. Cross training and test routing. Track
the largest regression on each condition and on both F64 end probes.
Disentangle access and weight changes with the same initial winners
used on later weights. Quantify how often the selected expert changes.

## Decisions before training

In each order compare each policy with its own start on the same
test route. Call H acquired if mean H probe loss drops by at least
0.03 bits per character. Report smaller changes as inconclusive.
For retention require all four F107 conditions and the two F64
end probes within +0.03 at the end before any return training.
Report intermediate excursions separately. Require both learning
and retention for an overall pass. Use the existing F107 margin
and report actual gaps. A difference below this margin can still
matter on individual returns.

To keep Table as a cheaper alternative also require average online
loss and final H loss within +0.03 of Free, every old probe within
+0.03 of Free and mean training prefix candidates at most 3.2.
Check both Table test rules against Free tested freely. Require
both orders. If both training arms forget, test protection before
growing the tree. If only restricted evaluation is costly, prioritize
access. If neither acquires H, distinguish strong initial transfer
from failure to adapt. No retuning or extra arms.

## Execution and stop

One GPU per order, RTX 3090 for SG and RTX 4090 for GS. Run both
training arms sequentially in alternating blocks on each device.
Save complete blocks and checkpoints to allow restarts. Stop for
nonfinite loss, changed control state, training contamination,
failed cost accounting or verification mismatch. Respect the
overnight deadline. A shorter run is provisional. Reproduce from
scratch on the same devices, checking decisions, model and optimizer
digests and scores. Independently rebuild passages and eligibility,
and recompute selected predictions. No cross-device speed claims.
