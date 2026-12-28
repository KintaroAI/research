# F00120 · Has a letter map explained enough of a change?

**28 December 2026** · [Experiment](../00120-map-residual/README.md) · [F117](00105-shared-spelling.md)

The first F117 results found an exact swap. Its repeat and F119's
two-learner comparisons are pending. Before treating a stable map
as a reason to release a learner, check it against changes that
a permutation can only partly explain. Is a large improvement
over the raw input sufficient? Test whether the remaining loss
is compatible with the ordinary text seen before discovery.

## Material and timing

One frozen F111 Most learner after 32,768 GPT-3.5 passages, both
SG and GS, seed 2701. No original bank. Test a supplied candidate
location independently of learning when to trigger. Use eight
disjoint windows of 1,024 new H passages in F109 order starting
after 32,768. Use only practice material. Preserve the old open
tests and leave the closed exam sealed.

Exclude any candidate sharing 48 consecutive bytes with earlier
ordinary H practice, earlier evaluation passages, the F118 open
test in its retained renderings, or a previously selected row.
Check all renditions, use the next row in order to replace an
exclusion, save indices and report counts. The unseen evaluation
here is strictly local to each fresh reset.

- Ordinary, familiar i/o, unfamiliar r/s and simultaneous i/o and
  r/s. The three swaps are the clean cases.
- Reversal of each word as in F118, before cropping. **Partial**
  applies the r/s swap on every passage, also reversing the words
  of every fourth passage. The system gets no schedule or phase
  hint. Both structural changes are negative controls for deciding
  a spelling map alone suffices.
- Exchange j and q as a low-frequency diagnostic. A correct map
  can be too small a gain to justify the extra path.

Each trial has 256 previous ordinary passages, 160 for map
discovery at the supplied onset, 256 for confirmation and 352
held for measuring the proposed decision. Use the F117
AdamW rate 0.01, one pass over the discovery rows only, one
temporary 27 by 27 table and no body updates. No replay. Read
the F99 row maxima at 128, 144 and 160. Require a nonidentity
involution satisfying that stability rule. Relabel the whole
observed input and targets and score all 256 logits. If the
candidate fails, serve identity. All arms get identical forecasts.

## Decisions fixed before fitting

Measure ordinary and mapped loss over the last 96 targets per
passage, before any use of that outcome. Confirm on 256 fresh
passages. Lock decisions before inspecting the last 352.

- **Stable** accepts any qualifying nontrivial candidate.
- **Gain** additionally requires the mapped reading to beat the
  unchanged reading on confirmation by at least 0.03 bits per
  character, the F115–F117 margin.
- **Residual** also requires mean mapped loss at most 0.03
  above the preceding ordinary baseline plus twice the standard
  error of their difference from the two empirical sample
  variances. Use this as a noise allowance, without a statistical
  confidence claim. Show a fixed +0.03 hurdle without it.

Primary success requires Residual to accept the exact map on at
least 90% of clean changes, separately in each order. Reject
every ordinary, reversal and partial case. Require a strict
reduction in false acceptances versus Gain, and no more than one
lost correct acceptance per order. If Gain makes no false
acceptance, the additional check is inconclusive. No tuning to
the outcomes. Separately evaluate the actual decision against
paired ordinary loss and raw changed loss on the untouched
352. Count harm and missed improvements. A partly restored
spelling may be useful even when it cannot replace another
learner. No deployment or retention claim from a frozen test.

Check source offsets and weights, candidate construction, all
loss comparisons and timing. Stop on overlap, changed parent
weights, nonfinite losses or unrepeatable scores. Repeat from
reproduced archives with CPU only. Archive diagnostic tables,
per-passage costs, choices, unseen results and an offline viewer.
