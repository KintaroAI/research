# F150 · Does a curriculum help a reader recover one remote digit?

**29 December 2026** · [Report](../00150-thin-cue/README.md) · [Admission rules](00138-thin-cue.json)

[F147](../00147-typed-cue/README.md) stopped its clean singleton test
after 480 updates. Dense 1471 mapped five different digits to 6 and
got half the answers right. Cross reached 60.5% on 16 copies at the
same start and 100% at 1472. Does the harder task need more practice
or can strong early cues teach a path that works when they shrink?

## One matched change

Use the same initialization and optimizer from scratch in both
schedules. Give Direct five times the earlier budget. Thin gets
one F147-length phase per repeated cue size followed by three
phases on singletons. Preserve weights and optimizer state across
all phases. No new symbols or distractors.

| Updates | Direct | Thin |
|---|---:|---:|
| 1–480 | 1 copy | 128 copies |
| 481–960 | 1 copy | 16 copies |
| 961–2,400 | 1 copy | 1 copy |

Match 2,400 updates, 19,200 query labels and 39,321,600 input
bytes per fit. Thin contains 564,480 answer bytes versus 19,200
for Direct. This comparison measures the value of the schedule
including stronger supervision from early repetitions. A win
would leave order versus exposure count unresolved.

Use the [F145 generator](../dev/rare_cue.py). A uniformly placed
run of digits 0–7 in block 1, 5 or 9 replaces uppercase filler.
The 2,048th byte is a question mark. Read only logits 48–55 there.
Train on the eight answers in shuffled order sharing one filler
per update. The answer and its repetition count are encoded only
in those input bytes. Match the underlying filler, block, position
draw and answer order. Use five successive chunks of 480 updates.
For chunk j from 0 through 4, use NumPy seed 145000 + model seed +
10000j, so the first chunk reproduces F147 and the final 1,440
updates match byte for byte.

## Models and measurements

Use [F143](../00143-crossed/README.md)'s four-layer width-256
readers. Dense has full attention and full projections. Exact has
full attention with the packed projections of Cross. Cross keeps
exact previous and causal current blocks plus four pooled slots.
Local fills these slots with zeros. Start all three packed readers
at identical weights per seed. Train in BF16 autocast on one RTX
3090 with fused Flash attention, FP32 weights, AdamW at 0.001, betas
0.9 and 0.95, decay 0.05 and gradient clipping at 1. Apply
cross-entropy before each update. Save loss and gradient norm every
40 updates. Count parameters, work, update seconds and probe calls.

Score only clean singletons on fresh held probe 150999 at step 0
and every 480 updates. Use the same 64 fresh fillers per distance
and all eight answers on each (512 answers per distance). Report
correct answers, per-digit recovery and the first sampled step
at which all three distances meet the 90% floor and remain above
it through the end. This is a coarse acquisition time. Save weights
and decisions at every post-training check. At the final step
also erase trained Cross's summaries. Keep probes out of updates.
Keep the closed exam sealed.

## Before admission

The fastest way to invalidate a pooling claim is to find that exact
attention still cannot acquire the singleton. Check these prerequisites
under the actual inputs and device. A broken measurement stops all
work until repaired and requalified.

* Verify F147 initialization and first chunk hashes for both starts
  including the weak Dense run. Check every phase's cue count,
  position, answer, balanced blocks and matched non-answer filler.
  Require disjoint suffixes across all training chunks and old and
  new probes. Check identical input and label bytes for the two
  schedules' last three chunks. Rebuild data independently.
* Require 100% raw cue recovery through the readout, zero after
  rotation and exactly 12.5% from the common suffix at every delay.
  Check GPU causality, packed initial weights, erasure, identical
  Local logits within sets and F143's numerical references.
* Use separate Dense pilots at seed 1470 on probe 150900. Fit each
  schedule to its full budget. Independently verify both. Exclude
  any schedule missing 90% (461/512) at any distance on the final
  checkpoint. Require zero gate errors and at least one qualifying
  schedule before the main comparison.

## Independent gates and verdict

For each qualifying schedule, fit **both** exact controls at
**both** main starts 1471 and 1472. Each start and schedule is
a separate decision. Train Cross and Local only on that pair when
Dense and Exact both reach 461/512 at every distance at 2,400
updates. Record failed pairs as blocked. Reverse the schedule order
at the second start. No extra fits. Stop on nonfinite updates,
shortcut detection or the 45-minute campaign budget from GPU
release. Verify checkpoint predictions, eligibility and decisions
using a second implementation of data and scoring.

* A schedule establishes reliable singleton access only if Cross
  reaches 90% at every distance on both starts while Local and
  erased Cross return exactly 64/512 per distance. A missing start
  leaves reliability unresolved. This is the F147 threshold.
* A final curriculum win requires that Thin passes, both schedules
  have full controls and Thin gains at least ten percentage points
  over Direct across all 1,536 answers on **each** start. Apply the
  symmetric rule for a Direct win. If both pass, report an earlier
  acquisition advantage only for a lead of at least one 480-update
  interval on each start. Treat inconclusive or mixed starts
  separately. No policy choice from unpaired results.
* Diagnose a cost of restricted attention at a distance only where
  both exact controls qualify, Cross misses 90% and Exact leads by
  ten points or more on both starts under that schedule. Report
  access and schedule effects separately. This probe tests a unique
  digit in synthetic filler, excluding ordering and prose claims.
