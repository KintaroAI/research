# F148 · Did graph replay cause the Dense failure?

**29 December 2026.** In [F146](00134-story-depth.md), Dense-1461
on the 4090 scored 0.893 bits/byte on the report text at 7,700 steps
and 4.423 at 15,400. The 100-step mean gradient norm before clipping
rose from 0.68 at 8,000 to 158 at 12,000. [F144](../00144-graph/README.md)
checked just eight updates for numerical agreement. Test whether
replay is necessary for the failure and whether a lower rate merits
a full comparison on the 4090.

## One matched test

Use [F143](../00143-crossed/README.md) Dense alone on GPU 0, the RTX 3090
in PCI order. Cross two implementations (CUDA graph replay and eager)
with two peak rates (0.0015 and 0.0003). Run each combination once,
graph high, eager high, eager low, graph low. Initialize from seed
1461 every time and verify the initial weights and full permutation
against F146 setup. Use the **first 20,000 updates** of that permutation
of 800,000 rows. Each arm sees the same 160,000 rows and 327,680,000
target bytes. Keep all three F146 cache files read-only. Use open
TinyStories only. Never access the closed exam.

Use the F146 four-layer, width-256 reader, 8 × 2,048, FP32 parameters,
BF16 Flash attention and the unchanged [F144 step](../dev/crossed_graph.py).
Both paths use the fused capturable AdamW optimizer with zero initial
moments, betas 0.9 and 0.95, decay 0.05 and clipping at one. Ramp
linearly for 1,000 updates to the assigned peak, then hold. Round
rates to FP32 after computing each schedule. Score each training
batch before updating. No timing comparison. All four arms are
diagnostic, with no candidate architectures and no extra seeds.

## Admission

A stale graph buffer, a changed stream or an unlearnable low-rate
control could invalidate this test. Check [the limits](00136-rate-check.json)
before training the four arms.

* Check cache digests, lengths, reader and trainer sources against
  F146. Check every input and shifted target in the 20k prefix and
  validation against the raw bytes. Require distinct training row IDs.
* Through the actual next-byte scorer, recover all 524,288 validation
  targets, reject every rotated answer and read eight uniform bits
  within 0.00001. Edits from positions 127, 128 and 1,025 on the
  first training batch must change no earlier logit by over 0.00001.
* At both rates on the first eight batches compare eager and graph,
  including the copied batch, rate, optimizer counters, nonzero weight
  change and sensitivity to stale first inputs and rates. All values
  must be finite. Require loss differences at most 0.01 nats and
  parameter differences at most 2% of eager displacement as in F144.
* In a discarded graph pilot at 0.0003, reach validation loss below
  3.29849 bits/byte by step 3,000. This uses F146's bigram threshold
  from its report text as a coarse learning check. Check the warmup
  boundary and independently rescore the saved pilot model. The pilot
  overlaps the main stream and provides no independent replication.

Stop on failed admission. Requalify after changes to inputs, scoring,
trainer or device. Use at most one hour including pilot and audits.

## Measures and decision

Use [F146 scoring](../dev/story_depth.py) on its fixed 256 validation
rows at steps 0, 500, 1,200, 3,000, 6,000, 7,700, 10,000, 12,000,
15,400 and 20,000. Also score all 4,096 report rows at 20,000.
Save weights and rescore the checkpoints independently. Log loss
and unclipped norm per update, RMS of Q, K and V weights by layer
every 100 updates, and first-layer projected Q, K and V RMS on the
same eight validation rows at each validation point. These scales are
diagnostics. Correlation with degradation cannot establish the cause.
End an arm on nonfinite values and retain its record. Follow finite
losses through 20k even if they exceed the F146 learning threshold
at 10k, to distinguish lasting damage from recovery.

* Call a collapse if validation worsens by **at least 0.50 bits/byte**
  relative to an earlier sampled best of at most 1.5, or becomes
  nonfinite after that milestone. A half bit costs 41% in perplexity,
  well below the earlier loss. Report maximum worsening and recovery.
  Failure to reach the milestone leaves collapse untested.
* A usable fit finishes at **at most 1.5** on both sets (the F146
  validation milestone), stays finite, and never worsens by over
  **0.10** against a previous sampled validation best from step 6,000
  onward. This allowance is twice the F146 practical comparison margin.
  For a longer trial propose 0.0003 only if both low-rate arms qualify
  and their final report scores differ by at most 0.05 bits/byte.
* If both high-rate arms collapse and both low-rate arms qualify,
  the higher rate is implicated and replay is unnecessary for failure
  on this stream. If only high-rate replay fails, repeat before
  attributing a capture effect. Otherwise leave the cause open. Report
  every cell. A pass covers one start on one device through 20,000
  steps. A full-length run needs fresh qualification.
