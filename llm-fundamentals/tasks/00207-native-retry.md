# F219 · Can a reader trained with Key use a requested exact read?

**29 December 2026** · [F202 native training](../00202-branch-long/README.md)
· [F212 requested reads](../00212-prompt-retry/README.md)
· [F195 paired stories](../00195-tree-recall/README.md)

F212 recovered names by restoring the attention operation its weights
had learned. F202 trained directly with a compressed view of older
keys. On seed 1461 the native Key reader got 13/128 medium pairs and
its matched Dense reader 97/128. Can a short request recover details
when the reader has learned to interpret summaries and empty slots?

## Frozen inputs and reads

Use the 100,000-update F202 Key and Dense checkpoints for 1461 and
1462, with each reader's verified record. Freeze the models. Evaluate
both seeds in FP32 on the 4090. The second was trained and originally
scored on a 3090. Check each matched baseline against its archived
medium scores. Keep F195's 128 medium (256–511 bytes) and 128 far
(640+ bytes) stories with **full 8192-byte right padding**. The
stories end within 2048 bytes. Padding preserves the native number
of zero votes. This cannot establish retrieval across an 8K gap.

Use the unmodified F202 forward for Dense and Key Base. Preserve F151
normalization, the native Triton key tournament, real preceding and
current 128-byte blocks, and two unit votes per remote interval
including absent slots. The first block also has a zero previous
block. Keep the original raw K/V of the current trajectory at every
layer. A caller can identify the query immediately before the second
name. It gives no spelling, first location or length.

* **Ask4** replaces four attention outputs beginning there in every
  layer. Use exact causal attention to all preceding and current raw
  entries before the output projection. These exact reads carry no
  summary or dummy votes. Other positions use native Key attention.
* **Stale4** moves that request 64 queries earlier. This displaced
  control has the same rectangle and requires advance notice.
* **Late4** starts one query later. The candidate's first letter has
  already been supplied before the first replacement.
* **Last4** uses Ask4's positions only at the last layer.
  **WideLast4** there reads at most 640 raw keys ending at each query.
  This suffix contains the first spelling at every medium scored query
  and excludes it at every far scored query. The keys themselves can
  reflect earlier text.
* **KeyDense** runs full causal Dense attention throughout with the
  same Key weights. Changing the entire history may hurt. The matched
  **Dense** control has its own Dense-trained weights.

Compute the complete cheap output before any replacement. Charge the
native rectangles and zero votes, exact query rectangles, causal pairs,
raw cache size, time and peak memory. One fixed request per story.
The optional full-history interventions have quadratic attention.
No speed or automatic-request claim.

## Measurement and decision

Score all four combinations of earlier and candidate name. Sum the
teacher-forced log probabilities of each candidate's actual letters.
A paired win requires both strict comparisons to follow the earlier
name. Report whole-name, first-byte, suffix and first distinguishing
byte counts by gap, shared versus different initials and name family.
Report matching and competing name costs in bits. Separate the initial
cost from the remaining letters conditional on each candidate's initial.
A ranking gain alone can come from making the wrong name less likely.
The 85 same-initial medium pairs include 78 Lily/Lucy stories.

On **each** start Ask4 must reach 80% of its remeasured matched Dense
count at medium gaps and beat both Base and Stale4 with a positive
lower 95% paired bootstrap bound. Use 5,000 shared whole-story draws,
seed 219. Any valid miss is negative. A missing reader or failed
qualification leaves the comparison inconclusive. Other contrasts
and longer gaps are descriptive. These open stories have been reused.

## Admission and verification

Pin F202 setup, source hashes, individual checkpoints, counters and
verified results. Check F158 fixtures and the F195 Dense qualification.
Require at least 80 medium Dense wins on each current start. On 1461
require identical baseline paired decisions and ≤0.00001 bits maximum
score drift. On 1462 allow at most two paired changes per reader and
0.005 bits mean absolute drift per reader. Report the maximum as well.
Small arithmetic differences may change discrete winners.

Check both gap groups and both initial classes on pilots. Test suffix
edits, independent log normalization, exact reads against direct FP64
causal sums, and a Dense reader loaded with Key weights. Repeat every
score independently from reloaded weights. Audit request locations,
work and paired conclusions. Stop on failed admission, nonfinite
values, discrepancies or a seven-minute command. Target seven minutes
for the study. No training or closed exam.
