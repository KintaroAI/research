# F251 · Does Key4 need the paths that overlap the earlier spelling?

[F242](../00242-path-transfer/README.md) changed 124 and 121
lost pairs into wins on two frozen starts. The other selected
paths may also reveal useful context. Intervene on the four
original choices at the final read, holding the model, input,
earlier layers, selection and descent fixed.

## Paired interventions

Reuse both F157 starts and every F242 packed prompt, including
256 report stories with 800–1,279 intervening bytes and eight
separate pilots at 8,192 bytes. Use FP32 on the RTX 3090 with
the F236 targeted read, as in F242. Score all four presentations
under the same causal history and teacher-forced candidates.
No training, corpus reselection, tuning or closed exam.

First choose exactly the four pooled entries per query and
head as usual, by query dot mean key, and compute their
normal descents. Only then classify each starting interval.
An interval hits if it contains **any** byte of the earlier
spelling. Check an equal-length span immediately before that
spelling as a location control. Use half-open intervals.

* **Base** leaves every original parent intact.
* **Key4** opens all four as in F242.
* **Hit** opens only selected parents intersecting the name.
* **Miss** opens the complementary selected parents.
* **Before** opens selected parents intersecting the preceding
  span. A parent can straddle both spans.
* **BeforeOnly** excludes those shared parents from Before.

When retaining a path, preserve its terminal key and every
sibling. For a dropped path restore its original parent with
the original count bias. Renormalize the entire disjoint read
once. Never re-rank or backfill. The two endpoints need no
labels. The other interventions use the true earlier address
and are privileged explanations of how this routing decision
works. A hit can refine neighboring bytes in the same parent.
This cannot distinguish identity information in those bytes
from information in a name byte or in earlier hidden states.

## Decision before scoring

Define the rescued set per start from F242's strict paired
wins under Key4 and losses under Base. A strict win requires
both earlier spellings to make the matching complete answer
more probable. Keep the membership fixed across interventions.

1. **Sufficiency.** Hit alone retains at least 80% of these
   individual rescued pairs.
2. **Necessity.** When only Miss remains, at least 80% of
   these same pairs cease to win.
3. **Specificity.** Across all 256 stories Hit beats Miss
   and BeforeOnly separately by at least five percentage
   points each with positive lower 95% paired bounds.

Require all three on both starts. The four-in-five criterion
follows F242's retention fraction but requires preserving
the same successes. The five-point minimum for the location
contrasts is F242's control floor. Report the number meeting
both necessity and sufficiency on the same story, plus those
helped by either alone or requiring the combination. These
are fixed interventions at inference, without any retraining.
Report failures even if aggregate win counts look similar.

Use 5,000 paired whole-story draws with NumPy seed 251 shared
across readers and starts. Report percentile intervals for
win differences, and resample the fixed rescued set separately
for the two conditional fractions. Include matching and swapped
costs, median influence, gains and losses against both endpoints,
and both F242 gap bands. Count retained paths, splits, individual
source bytes exposed, whole-name coverage at first and any
query, and the number of parents shared by both spans.
Report the cost of the actual four-path discovery for every
diagnostic. Also show the work retained in each final partition
separately. There is no savings claim.

## Integrity, traces and verification

Use the [registered setup checks](00239-path-hit.json). Pin F242
source and evidence, F157 hashes, packed streams and controls.
Check all source bytes begin pooled, both Dense baselines qualified
and both endpoints reproduce every paired decision and spelling
cost within 0.001 bits against F242 before the intervention
comparison. Check all/none selection against native reads,
independent interval classifications, disjoint coverage and
direct FP64 readouts on pilots. Check suffix edits, visible edits,
and demonstrate that disabling the paths changes output. Test
the paired criteria and their boundaries with synthetic inputs.

Write compact JSON traces for the first eight report rows per
gap band in file order, chosen independently of outcomes. Include
the name pair, zero-based byte offsets, the four starting intervals,
depths, overlap flags and terminal keys for each head at the first
answer query for each earlier spelling, and all score matrices.
Save no story text. Verify these against both answer variants,
the selected cover and full results.

Require the original Key4 path counts, split work and name
coverage on all report rows. Independently audit the results,
trace format, interval statistics and decisions. In a fresh
process replay paths and verify all complete spelling scores
with alternate FP64 reductions within 1e−6 bits. A failed
prerequisite stops comparison. A verification failure,
missing evidence, nonfinite score or command over ten minutes
is inconclusive. A qualified miss is negative.
