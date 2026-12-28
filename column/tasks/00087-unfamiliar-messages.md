# C96 · Can the messages themselves tell a reader how to reconnect?

**Plan · 28 December 2026** · [Experiment](../00096-unfamiliar-messages/README.md)

[C91](../00091-crossed-pairs/README.md) composed frozen readers
using knowledge of parity and raw addresses. Test whether simply
rejecting signals already present can recover the same transfer.
The candidate class is deliberately small. We still supply two
readers trained on the same task, four wires and an invitation to
try new combinations. The closed exam stays sealed.

## A local decision without task feedback

Use the same 48 frozen C86 readers. The circuit gets their
four incoming bits, both old outputs and access to either
old two-input operation. Hide the raw inputs, pair identities,
signs, meanings, upcoming task and all labels. Permute the four
wire positions on each run and keep that permutation fixed.
Observe fresh 24-bit scenes before the new task. Draw 16 streams
per layout, both independent uniform scenes and one-bit walks
from uniform starts. Use separate seeds. Exclude every old
practice and test vector on that layout when drawing the stream.
Revisits within new walks are allowed. Only the four wire values
and two answers reach the learner. No replay.

Call each frozen operation on every unordered pair of distinct
wire positions. For each candidate, keep a flag saying whether
it ever differed and ever agreed with each old signal or a
constant. Do the same for cross-operation candidates. An
eligible signal must have done both against every old signal
and the constant. Choose the first pair, one candidate per
operation, with two eligible outputs also differing and agreeing
with one another at least once. Use lexicographic order. If there
is none, stay with the old messages. Detect duplicates up to
sign, without assuming the form of either operation. Inspect
prefixes 4, 8, 16, 32, 64 and 128, independently of later scenes.

## Controls and evaluation

Freeze choices before training readouts. For each reader and
practice subset repeat C91's eight reports, new four-entry
readouts, conflict-based selection and scoring on the remaining
eight rows. Each task starts with empty counts. Compare with:

- Select and the supplied C91 Cross. Verify their totals on every
  task. Neither participates in discovering the circuit.
- Uniform. Keep exactly the same opportunities to add a route.
  Whenever one is added, use a pair drawn uniformly from the
  36 assignments, including ones that repeat a signal. Compute
  the exact mean. Match the search, calls and readout budgets.
- As a diagnostic give Uniform a route even when the gate stays
  shut. Track any gains the gate forgoes.

Score actual old and new predictions, signs up to complement,
unnecessary branches, lost and gained predictions, harmful tasks
and budgets. C91's labels for tasks and meanings are reserved for
auditing. Cache only computationally identical votes and verify
all reported totals. Check reader and layout variation. Report
search overhead separately, including all candidate calls and
comparison storage. The 16 streams reuse learned networks.
They are not independent training seeds.

**Primary test at 32 observations**, separately for independent
scenes and for walks. Require all the old answers unchanged,
no branch on an identical pairing and every added branch to
compute both missing messages up to order and signs. Cover at
least 90% of eligible reader streams, reduce held error by
at least two percentage points overall versus matched Uniform
and finish within one point of C91 Cross. Require a strict gain
over matched Uniform on each layout. Other prefixes are diagnostic.
Measure time to first useful choice, including right censoring.
Do not increase the window in response to results. Repeat from
fresh output, check the archives with a second implementation
and render the learned wiring and a missed opportunity.
