# F272 · Can a discrete summary restore its child symbols?

[F264](../00264-subword-rate/README.md) tests discrete storage at one
level. [F263](../00263-subword-recursion/README.md) tests continuous
recursion. Combine the two. Start from the G4 checkpoint. This is
a feasibility test of the strictest storage condition in the series,
with eight categorical choices for every node, even at the top.

## The channel

Keep the four-layer language Transformer shared at all four levels
and in both directions. Use exactly the F264 G4 lookup. Each of
the two positions holds four separately chosen 12-bit symbols.
Each 64-dimensional chunk selects one of the 4,096 rows. All nodes
share the dictionary. A full message occupies 12 bytes. With
eight IDs per leaf and two children per parent, summaries cover
8, 16, 32 and 64 subwords. Reuse the F263 level and query layout.
When writing a parent, use the final two request states after four
child slots. When reading, feed the parent and four queries into
the same Transformer. The four query outputs must predict sixteen
categorical choices for two children. Take hard maxima even for
predicted children, then feed their selected vectors to the next
step. Only those IDs may pass between levels.

Use F263's four reconstruction terms, giving equal weight to the
mean token cross-entropy from each clean starting height. Add 0.1
times the mean cross-entropy of each one-step prediction of the
true child IDs. The target indices are detached. Class logits are
16 times the chunk cosines as in G4's usage penalty. Use G4's soft
usage penalty at each of the four writing levels, then average.
Use the G4 straight-through estimator and selected-row gradients
for the upward and downward messages. Test one choice of loss.
Check whether learning to restore children also changes what the
leaves encode. Count repeated and constant codes.

## Falsification and controls

On the same 2,048 F263 report blocks, score every subtree starting
at every depth. Report token accuracy, exact eight-token leaves,
whole spans and loss in bits. Replace the starting packet with one
from half the panel away. At each expansion compare predicted and
original IDs, whole packets and cosine. Report one-step and
free-descent scores separately. Include per-level distinct packet
count, largest share and effective alphabet per slot and group.

A useful hierarchy should beat a cheap choice to preserve only
one half. As a control, store one complete leaf packet per span
at the same 12-byte rate. Read it once, copy the decoded words to
all positions and average over all possible choices of the retained
leaf. Also copy one real child twice as a local baseline for
symbol recovery. Report any loss relative to the initial G4 leaves.

Primary success requires all of the following.

* At least 85% correct tokens at eight IDs.
* At every longer starting span at least five points over copying
  a single leaf, ten points over a donor and at least one point
  above the identical-footprint method that keeps **one intact
  leaf and guesses the most frequent training ID elsewhere**.
* One-step child ID accuracy at least two points above the
  best individual **position-only** default for each of the
  sixteen child fields, estimated on this panel as a generous
  baseline. Count exact child recovery separately.
* No single packet exceeds 5% at any height.

The same-rate copy-one-child symbols control is diagnostic. It
would transmit a real lower-level message rather than generating
both of them. This experiment measures reconstruction. A readable
child might still be wrong about a name or about who did what.

## Training and measurement

Train the whole tree on PCI device 0, RTX 3090, F257 train, 30,000
updates, 32 blocks of 64 subwords drawn uniformly with replacement
per update. Seed 2721 for new weights and starts. AdamW as in F263,
peak 0.00015, 1,000 warmup and cosine decay to a tenth. Track
0, 500, 2k, 5k, 10k, 20k and 30k on F263 validation. At 10k stop
if both 5k and 10k show less than 70% leaf accuracy or if both show
under five points over donor at 16. No checkpoint selection. Stop
at nonfinite updates or if a command exceeds 80 minutes.

Require initial G4 leaf equivalence including the actual 12-byte
payload, no information from unrelated suffixes, exactly matched
codebooks, oracle and damaged-child controls, gradients to merge,
expansion and every dictionary group, fresh moments and zero/positive
rate controls. Save packets and terminal weights. Decode from the
saved packet after erasing all text. In a fresh process check greedy
text and ID paths with an independent CPU unpacker at every expansion
and recheck the original writer. Costs must agree to 1e−5 bits.
Recount scores, schedule and decision independently. Keep the closed
exam sealed.
