# C102 · Can the old answer identify whose messages are useful?

**Plan · 28 December 2026** · [Experiment](../00102-rival-messages/README.md) · [C97](../00097-distracting-wires/README.md) · [C91](../00091-crossed-pairs/README.md)

C97 needed only a second derivation of a novel signal on disjoint
wires. The extra wires had no such support. Offer both learned
circuits of the distracting reader. A second derivation can now
support the wrong task too. Does requiring the proposed messages
to restore our own answer identify the right task?

## Keep the ambiguity visible

Reuse the 48 pairs of frozen C86 solutions in C97, their six
layouts and each reader's opposite reader on the ring. Keep the
target's four wires, the opposite reader's two Demand wires and
their C97 shuffle. Insert the opposite reader's two Shuffled
wires in ordered slots sampled without replacement among eight,
using a separate Python Random seed
`rival-{seed}-{kind}-{trial}-{reader}`. Both families are signed
two-bit parities on disjoint raw inputs. Two layouts can yield
different alignments even though they solve the same old task.

Looking only at the frozen C86 structures before this test gives
four strata. In **30** cases both families have different
groupings between circuits. This is the main challenge.
Five have different groupings on our own side alone, five
on the opposite side alone, and eight on neither side. All
48 enter every run. The evaluator alone gets these strata.
Reconnection never sees the identities, signs, addresses, grouping
status, rival answer, training targets, probe scores or next task.

Use C97's independent redraws and single-bit walks of 128 scenes.
Keep trials 0–15. Add 32–47 by the same generator, skipping
16–31 used in C97. Exclude C86 vectors as before. Verify that
removing the two new wires recovers C97 scenes, order and choices
on reused trials. Both groups share the same frozen networks.

## Compare four rules

For each scene supply just the eight shuffled wires, two old
answers on our own task and calls to those two operations. Call
each on all 28 pairs. Compare all 784 ordered proposals with
the old observations and with one another as in C97. Store
whether each comparison has ever agreed and ever differed.
Keep the first passing assignment in shuffled lexicographic order,
or add no route. Freeze separately at 4, 8, 16, **32**, 64
and 128 observations. No training during this search.

- All methods except the random control require two mutually
  distinct novel bits. Each must differ and agree at least once
  with every wire, old answer and zero.
- **Twice** requires each novel bit to be reproducible up to
  sign by the opposite operation on a disjoint pair of wires.
- **Echo** instead requires that the first old operation applied
  to the two new bits restore its own old answer, up to sign.
- **Both** requires both conditions. This is the direct test of
  adding old-answer validation to Twice.
- **Unique** withholds Both's choice if any surviving assignments
  represent different pairs of signal histories up to exchange
  and fixed complements. Use only comparisons already observed.
  This tests whether apparent redundancy includes an unresolved
  choice. It does not guarantee that unseen rows will agree.

An anticipated failure is copied inputs. If both families repeat
the same groupings, duplicated signals u, v and d can give
u XOR d and v XOR d twice on separate wires. Their parity
recovers the old answer. Using the other distracting signal can
also pass. Measure wrong additions even if the new task never
uses them. Enumerate every assignment on all 256 combinations
of relevant and opposite inputs after discovery. Distinguish
observed ambiguity, exact equivalence and missing coverage.

## Same search, same transfer opportunities

For the 30 difficult cases evaluate Both against Twice, Echo
and a uniform random assignment, matched to Both's openings.
For the wider test use all 48 and match the same controls to
Unique's openings. Average Uniform exactly over 784 assignments.
Also report unconditional choices. Charge every method the
same proposals, validation calls, comparisons and state. Price
the removable cost of validation. Keep Select with the two
old routes and supplied Cross as references.

After wiring, run C97's 24 nonlinear tasks and all 12,870
subsets of eight of the 16 relevant inputs, in increasing
order. Reuse C97's bank of independent four-bit training draws
for the opposite inputs in opposite Demand order. Within the
second pair put first the bit grouped with the very first bit
by the opposite Shuffled circuit if the groupings differ.
This leaves both C97 Demand outputs unchanged. Use actual frozen
tables throughout. Each submission earns one correctness bit.
Use the least conflicted table, Demand then Shuffled then extra
in ties. Update all present four-entry tables after each
forecast. Test the other eight rows with all 16 opposite inputs,
weighted equally. Cache only equivalent votes up to a fixed
entry renaming. Check held and live counts against C91 and
C97 where applicable. Report fixed and lost answers, use,
sensitivity to extra inputs and accuracy when the missing
pair is needed. Reused evidence does not give independent draws.

## Decisions fixed before the run

Judge the 30-case Both test and all-48 Unique test separately,
at 32 observations. Judge independent scenes and walks separately.
In each case both trial groups must pass C97's margins. Require
every old answer preserved, no wrong or unnecessary connections,
at least 90% recovery, at most one percentage point more held
error than supplied Cross, at least two points less than each
matched control and a gain over matched uniform on all six
layouts. Report the difference from Twice on every layout.
Call validation useful for competing groupings only if the
30-case test passes. Credit the ambiguity safeguard only if the
wider test passes and it prevents wrong additions there. If
Both and Twice tie, these data leave the extra cost unjustified.
Other windows are diagnostic. Stop for leakage, damaged frozen
states, invalid reference checks or irreproducibility.

CPU only. Commit before running, test before and after,
independently reconstruct histories, choices, costs and votes,
repeat from scratch, compare exact evidence and inspect an
offline viewer. Leave the closed exam sealed.
