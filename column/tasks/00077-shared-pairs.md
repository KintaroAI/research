# 00077 · Can readers build a shared layer from scratch?

**28 December 2026** · [C86](../00086-shared-pairs/README.md) · [C84](../00084-relative-messages/README.md) · [C74](../00074-frozen-messages/README.md)

C74 supplied local labels to both layers. C84 removed lower
labels after training the upper layer. Try building both layers
anew with only upper correctness bits. Here the readers can all
inspect the raw inputs during discovery and the environment
changes one raw bit at a time.

**Hypothesis.** When input pairs recur in several readers'
requests, grouping those pairs will save sender calls at equal
accuracy. A reader's four relevant bits are consecutive on a
hidden ring. Each adjacent pair belongs to three such quartets,
a pair at distance two belongs to two, and the endpoints of a
quartet occur together just once. Demand could thus identify a
useful grouping even though parity permits all three partitions.
This is a property of this layout. Also compare with using a
single table directly, which might already suffice.

## Information and budget

Reuse C84 raw walks and probes for 8401–8404. Add two independent
layouts 8601–8602 with the same generator. Eight hidden ring
positions among 24 fair bits give eight adjacent XORs, each
independently complemented. Each reader predicts the XOR of
two lower truths two positions apart. Randomize reader order.
Supply no ring positions, relevant inputs, reader roles, signs,
intermediate targets, change index, weights or routes. There
are no extra message distractors here. Readers propose their
own links. Stage boundaries and arities are supplied.

Start from a fair vector and flip one uniformly chosen input
at each of the next 1,023 steps. Each reader forecasts before
getting one correctness bit on every step including the first.
It recovers its true answer from the bit and its own guess.
Guesses are zero before the output table starts learning.
Never replay examples or train from probes.

1. **1–256, find inputs.** Each reader counts co-changes of
   each raw input and its own answer. Keep the top four,
   breaking ties by raw position. C84 found the needed inputs
   by 128. Allow another block for twice as many relevant bits.
2. **Form pairs once.** Request all six unordered pairs of each
   quartet. A candidate returns its number of requesting readers.
   Prefer the full partition with the largest smaller count,
   then largest sum. Use an independent fixed random order per
   reader to break ties. Create one sender for each distinct
   selected pair. For a shared sender, the first subscriber by
   public address teaches. Record all requests and subscriptions.
3. **257–512, fit senders.** Send each sender one bit per step,
   whether its teacher's answer changed. If the sender's pair
   changed, compare the bit with each candidate table's change
   between previous and current patterns. Keep five mismatch
   counts, one for each genuine two-input Boolean rule up to
   complementation. Minimize mismatches, breaking ties by
   lexicographic order with first table entry zero. Freeze and
   orient each table to answer zero at its scene 256 pattern.
   Neither the chosen pairing nor its function has to be unique.
4. **513–1,024, fit readers.** Compute each sender once per
   scene. Each reader learns a four-entry vote table from its
   two messages and its own recovered target. Use signed margins
   with zero on ties. This can absorb either sender orientation.
   Freeze after 1,024. Charge early guesses in the live totals.

## Controls

Keep the same evidence, budget and per-reader tie order.

- **Demand** uses the counts as returned.
- **Shuffled** independently permutes the six returned counts
  per reader before choosing. Merge identical chosen pairs.
  Match all 48 requests, replies and 24 partition comparisons.
  Charge actual differences in the resulting work.
- **Private** gives each reader its first partition in the
  random order and a private copy of each selected sender.
- **Copies** uses Demand's partition rule with private senders.
  This isolates deduplication from grouping. A copy always
  learns from its own subscriber.
- **Direct** keeps one 16-entry vote table per reader over
  the four discovered raw bits, learning from 257 through
  1,024. It needs no pair proposals or intermediate messages.
  This simple reference has more chances to fit its output.

## Score and decision

Report each layout, the reused and fresh groups separately
and all failures. Record live errors by 128 scenes, input
recovery at 256, sender ties and tables at 512, final paths,
calls per scene, messages, feedback, table sizes, routing work
and CPU. Separate learning, ordinary serving and diagnostic costs.

Test frozen forecasts on 512 fresh fair recipient vectors per
layout and swap in the full message vector of each of 512
independent donors. Count joint success on true disagreements
when both recipient and substituted answers are correct. Also
flip each sender in isolation and count changed subscribed and
unsubscribed outputs. Only the evaluator can see these labels.

Credit a reader for any complete, correct four-bit function,
requiring its exact support, all upper patterns observed and
all 16 outputs right by enumeration. Separately count intended
adjacent lower rules and paths, allowing either sign on each
sender, and correct paths using other pairs. Score literal and
sign-adjusted lower errors on recovered ring pairs. Hidden
signs and pairings need not be identifiable from outputs.

- Require Demand to solve all eight readers with zero frozen
  errors per layout, matching C84. Require joint successes on
  all donor conflicts with at least 1,800 conflicts per layout,
  all subscriptions sensitive to single flips and no off-route
  response.
- Credit demand-based sharing only if it also uses strictly
  fewer sender calls per scene than Shuffled, Private and
  Copies on **each** layout at no higher recipient error.
  Equal call counts leave the benefit unresolved. Count
  actual training and serving costs separately. Compare with
  Direct on accuracy, live mistakes, inference calls and
  storage without assuming a general efficiency improvement.

CPU only, fixed budgets and open probes. Stop for broken
isolation, budget mismatch, failed reconstruction or a
nonidentical repeat of evidence, summary or viewer. No tuning.
