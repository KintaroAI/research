# F155 · Do the longest cues need to come first?

**29 December 2026** · [Report](../00155-cue-order/README.md) · [Admission rules](00143-cue-order.json)

[F150](../00150-thin-cue/README.md) improved single-digit recall
on both starts, but gave Thin 29.4 times as many answer bytes as
Direct. Does descending order help when every example is identical
across conditions? Compare Cross with itself. Leave the closed exam
sealed.

## Three orders of the same batches

Rebuild F150 Thin for starts 1471 and 1472. Add 1551 and 1552
using the same generator. For each seed make five chunks of 480
updates with 128, 16, 1, 1 and 1 copies. Call the first two chunks
L and S. Each update contains one new 2,048-byte uppercase filler,
a contiguous run of the answer in block 1, 5 or 9, and a final
question mark. Eight shuffled answers (0–7) share the filler and
position. Train only on the eight digit logits at the question mark.

* **Thin** uses L then S. Refit both original starts as well as the new ones.
* **Swap** uses S then L. This reverses the order of chunks, preserving
  each chunk's internal order.
* **Mix** alternates L1, S1, L2, S2 and so on. Like Thin, it finishes
  on S480. Each consecutive pair contains both widths.

After 960 updates every schedule has seen **exactly the same 960
batches**, including answers, fillers and positions. All receive
the same final 1,440 updates in identical order. The two earlier
chunks each span 160 batches per distance. At 960 updates there
are 7,680 labels, 552,960 answer bytes and 15,728,640 input bytes.
At 2,400 the counts are 19,200, 564,480 and 39,321,600. This design
tests batch order including recency and the changed ordering of
fillers. It cannot isolate individual mechanisms of transfer.

Keep F150 Cross weights at initialization and use the same optimizer
configuration throughout. Use four layers at width 256, packed
projections, exact nearby blocks and four pooled slots. Keep FP32
weights, BF16 Flash attention and fused AdamW on PCI-order GPU 0
(RTX 3090), rate 0.001, betas 0.9 and 0.95, decay 0.05 and gradient
clip 1. Record cross-entropy before updating and log loss and norm
every 40 steps. Preserve weights and moments across phases. Rotate
the run order across starts, starting with Thin, Swap, Mix.

## Before admission

A broken singleton probe could hide a useful ordering. A changed
batch could create a spurious ordering effect. Check both.

1. Rebuild and hash the original Thin chunks and initial weights.
   Independently regenerate all inputs. Verify the exact batch
   permutations and common ending for every schedule and start.
   Check the new held suffixes against training and prior probes.
2. On the new held set (seed 155999), require a raw digit oracle
   to score 512/512, a rotated answer zero and the common suffix
   64/512 at every distance for 1, 16 and 128 copies. Run F143's
   independent projection and attention checks and GPU causal
   suffix intervention.
3. Use the [F150 archive](/home/user/data/research/llm-fundamentals/exp_00150/results.sha256)
   with SHA-256 `4fb0621154a54bebb8561b56f9beedaf5d33290293c6bd7ea8a90f300f804ade`.
   At both starts replay Thin's 960 and 2,400 Cross checkpoints,
   final Dense, Exact and Local, and final Direct Cross for context.
   Require identical archived singleton decisions on 150999,
   including saved erasures. On 155999 require both Thin exact
   controls and Thin Cross at 960 and 2,400 to score at least
   461/512 at every distance on singletons. Require Local and all
   erased Cross checkpoints to score exactly 64/512 per distance
   with identical logits across each set. Recheck these scores
   independently. Stop on a failed prerequisite. Archived controls
   qualify the task. Make no comparison of architectures.

## Evidence and decisions

The **primary endpoint** is held singleton accuracy after 960
updates, before any singleton training. The secondary endpoint
uses the same test at 2,400 updates. Report the two separately.
The probe has 64 unique fillers per distance with the eight paired
alternatives. A pass requires at least 461/512 at every distance.
Use the same new probe on every model at steps 0, 480, 960, 1,440,
1,920 and 2,400 without updates. Report per-digit recovery and the
first sampled pass followed only by passes. Erase older summaries
at 960 and 2,400. Check both repeated widths on the same held
fillers at 480 and 960. Only at 960 have all schedules had the same
opportunities. Require a pass on both repeated probes at 960 before
crediting a difference to transfer of an acquired skill.

* Call a schedule reliable at an endpoint if it passes on all four
  starts. If a different order passes on all four, descending order
  is unnecessary for this threshold. If the two earlier Thin starts
  fail to repeat a pass, flag the instability at that endpoint.
* Credit a practical ordering advantage only to a reliable order
  leading **each** other order by at least ten percentage points
  (154/1,536) at that endpoint on **every** start. This is F150's
  margin. Otherwise keep mixed outcomes descriptive. A tie at the
  ceiling cannot rule out an earlier difference. Report start-wise
  gaps, without treating eight alternatives as independent samples.
* Verify every saved checkpoint, intervention, score and verdict.
  Stop for nonfinite updates, shortcut leakage or the time limit.
  Up to 12 fits, one lab item and 45 minutes including reporting.
  Target 20 GPU minutes including checks. Release by 08:17 UTC on
  29 December. Skip the last start if less than six GPU minutes
  remain before starting it. An incomplete matrix supports no
  four-start verdict.
