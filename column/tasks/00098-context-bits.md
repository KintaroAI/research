# 00098 · Can a sender learn from the last visit to each context?

**28 December 2026** · [C107](../00107-context-bits/README.md) · [C105](../00105-visible-changes/README.md)

In C105 the teacher could hide a change. Once its answer
changed under a particular partner input, later silences
under that input became reliable. Yet 26 of 384 senders
remained tied. Full raw records ruled out nine of ten wrong
choices. Test whether remembering just the last observation
at each partner input helps on fresh walks.

## Data and timing

Reuse all 48 C105 layouts. Add two fresh blocks of 24, seeds
10701–10724 and 10725–10748 with C105's generator. No inherited
weights. Use the same hidden detectors, eight gates per layout,
supplied two-input groups and routes, first subscriber as
teacher and clean walks of 1,024 scenes. Each reader recovers
its answer from its guess and a correctness bit after predicting.
There are no hidden labels or flip indices in training.

Keep teaching through 512 and practice the output from 513
onward. In every teaching scene each sender reads its own raw
pair. Its teacher sends the other pair's raw pattern and the
current recovered answer, three bits total. Charge for this
denser channel relative to C105's requests only on changes.
No method gets extra training scenes.

## The record is a memory of past experience

**Last** stores one two-bit own input, one teacher answer
and one validity bit at each of four partner patterns, 16
bits per sender. On each visit retrieve that pattern's
previous record. Compare answers if the sender input differs.
An answer change proves the context sensitive. Set its
witness bit and teach a change. Teach an equal answer as no
change only once that bit is set. Overwrite the record on
every scene. A return can compare inputs that differ in
either bit or both. Use the same five genuine lower rules
modulo complement as C105. Eliminate any contradicting an
accepted comparison. With clean reports the true one should
survive. At 512 choose the first survivor in C86 order.
Orient to zero at scene one. Store a five-bit survivor mask,
four witness bits and the initial two bits separately.

- **Adjacent** uses Last's access, slots, overwrites and
  candidate comparisons, discarding their effect if the
  partner pattern differed on the preceding scene. Keep
  two previous partner bits for this check. Require exact
  C105 Visible decisions and forecasts on old layouts.
- **First** keeps the first record per partner pattern,
  keeping the same capacity. Count any repeated comparisons.
- **Changes** uses Last with only unequal answers as lessons.
  **Known** does the same on adjacent visits and excludes
  lower XOR as in C105. **LastKnown** adds returns to Known.
  This extra prior is valid on these data. Run candidate
  checks on all contrasts of distinct own inputs before
  deciding whether to use them. Compare actual work.
- **Pattern** stores every distinct raw input combination
  and its answer in 16 slots with one validity bit and one
  answer bit each. At the cutoff, use every unordered pair
  within each partner pattern containing both answers.
  This re-examines stored observations. Retain one such
  table per sender. Discuss sharing a table per teacher.
- **Direct** predicts from the same 16 raw combinations,
  starting on the first scene. **Late** starts at scene 513.
  With clean deterministic feedback, storing a valid bit
  and the last answer at each slot suffices. Use zero on a
  miss. Two-layer readers keep C105's four-entry majority
  vote table on their two messages, with zero on ties.

For old layouts reproduce C105 Visible, Known, Direct and
Late input streams, selected functions, votes or equivalent
readouts, predictions, reports, frozen evaluations and
probes. The memory accounting excludes write-only evaluator
logs. Include the second layer and distinguish working from
frozen storage. Give actual reads, messages, comparisons,
counts of retained observations and CPU.

## Decisions before execution

1. Score lower rules up to sign at 64, 128, 256, 384 and
   512, including evidence uniqueness and actual correctness
   after ties. At 640, 768, 896 and 1,024 require every output
   entry visited and the correct function on all 16 assignments
   to solve a reader. Count frozen mistakes on 512 disjoint
   recipients per layout and live errors separately. Repeat
   C105 donor substitutions and single-sender flips at 1,024.
2. Credit Last over Adjacent only with strictly more uniquely
   identified and correctly selected senders at 512, more
   solved readers and fewer test mistakes at 1,024 **in each
   fresh block**. Check sensitivity to omitting a layout.
   Apply the same criteria separately to First, Changes, Known,
   LastKnown and Pattern. Compare only the last two measures
   to Direct and Late. Treat ties as inconclusive. No aggregate
   claim based on the old cases.
3. Count extra informative comparisons between separated
   visits. Check that every Last survivor also survived
   Adjacent, and every Pattern survivor also survived Last.
   Trace eliminated mistakes, lost or retained ties and any
   wrong actions. In particular check 10105 and 10510. Keep
   true lower changes, gate visibility and C105's full-record
   compatibility analysis evaluator-only.

CPU only. Stop for failed reconstruction, stale controls,
lost true candidates, leakage, mismatched Last and Adjacent
budgets or a repeat that changes scores, histories or viewer.
Keep all outcomes. No tuning, added seeds or closed exam.
