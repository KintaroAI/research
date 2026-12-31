# F535 · Does the nearby check help on unedited text?

[F530](../00530-recsa-decoy/README.md) protected intact names
against artificial remote copies with a strong nearby match.
Does that rule help when the reader gets no announced question,
the copies can be unrelated and the forecast can be any subword?
[F525](../00525-recsa-call/README.md) paid an extra .000611 bits
per wordpiece, .00729 on names and .01175 when no eligible
older mention had the same spelling on the earlier panel.
Freeze all models, calibration and thresholds. No closed exam.

## Fresh windows from open data

Use open TinyStories JSON shards 35–38, 128 windows per shard.
These are separate from the F146 training sources and F459 report
stream and from F534’s shards 39–41. Exclude canonical document duplicates against the shards
used in the F146 cache, among selected stories and against known
name probes from F228, F235, F242, F325, F413 and F528. Use source
order without selecting on the model, tags or occurrences. Join
stripped nonempty stories with double newlines, use F257 BPE and
take 16,385 tokens, discarding any unused tail of the last story
before starting a new window. Report exact training overlaps of
the final 128 targets and actual caller contexts. These shards
have been open to earlier studies. This is a new evaluation stream
for this policy. The final exam remains sealed.

Observe each real prefix and predict the next subword at each
of the final 128 positions. Keep all 65,536 predictions. Earlier
temporary choices do not alter later states. Predictions cannot
access the target, future positions, question flag, panel or
absence label. Use [F521](../00521-recsa-trigger/README.md)'s
temporary read, F441 locator, F444 tree and F525 caller, with
the original devices, fixed padding and the F530 local check.

## Four policies plus always reading

* **Local** is Age4 with no intervention.
* **Always** opens the strongest remote proposal from the beam
  of eight, with virtual keys 128 to 121 places behind. Every
  eligible record is at least 512 positions back.
* **Learned** takes Always if the frozen caller on the last 32
  visible wordpieces scores above −2.21875, otherwise Local.
* **Guard** first uses Learned. Accept a call only if its remote
  score exceeds every local score (56–511 positions back) by
  more than .00001. An empty local pool permits the read.
* **Uniform** uses the expected performance of choosing the
  same number of calls as Guard uniformly among Learned calls
  within each window. Weight each caller's outcome by its chance
  of being picked. This offline control alone uses read counts
  from the rest of the window.

Evaluate both forecasts in full offline. Use mean extra log loss
in bits per predicted token against Local. Count top choices gained
and lost, large harms and useful reads forgone. Report results on
the 404 F441 name IDs, other targets and names with no matching
eligible remote spelling. Also show names with a remote match
but none in the latest 512 tokens. These subsets use true labels
only for scoring. Name identity alone cannot certify relevance.
Charge remote work, local comparisons, repricing, calls, model
passes and evaluation overhead separately. No timing claim.

## Decisions

Require positive mean savings over Learned across all subwords,
with a positive lower 95% bound. For Guard keep the F525 limit
of at most 15% searches and costs versus Local at most .002
bits per subword overall and .05 per name target. Also require
at most .010 bits per absent-name target, a tighter stress limit
than F525's earlier point cost. Require the upper confidence bounds
to meet all three loss limits. Test savings over Uniform separately
with a positive lower bound to establish a benefit of assignment.
If an estimate fails a point requirement mark negative. If only
a bound fails mark inconclusive. Use 5,000 paired percentile draws
of 128 complete windows within each shard, seed 5351.

## Before and after

Verify input hashes, source separation and unchanged weights.
Require at least 1,600 name targets and 200 without a matching
remote spelling. Qualify against the prior panel by reproducing
F525's calls and costs, rerunning at least two F521 windows with
the actual reader and retrieval pipeline and recovering addresses,
work, logits and forecast decisions. Check F530 guard ties and the
prior evidence of helpful reads. Perturb a hidden suffix and verify
earlier predictions, keys, caller and decisions. Test the expected
random control by enumeration, probability arithmetic and verdict
limits. Stop on a broken control or nonfinite output. Archive
the source windows, rankings, caller outputs and scored forecasts.
Recreate forecasts in a fresh process. Independently audit sources,
availability, search, policy choices, costs and thresholds on CPU.
