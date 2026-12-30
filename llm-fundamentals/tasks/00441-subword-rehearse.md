# F453 · Can listener practice make several messages useful together?

[F449](../00449-subword-chain/README.md) showed a specific
failure. The reader used older details for repeats, yet
concatenating four messages cost more than a single message on
average. Keep the [F440](../00440-subword-courier/README.md)
writers and both language models frozen. Change only how the
second model's forecast adapter practices reading messages.
Measure whether four help, whether single-message reading
survives, and whether practice on two transfers to four.

## Same messages, examples and optimization work

Use Joint, Predict, MeanB and Recent. Each writer supplies the
first 15 IDs of each block as its stored FP16 vector and the
sixteenth as a literal embedded by B. Start four copies of
each F440 B forecast adapter from identical method-specific
weights. Freeze the independent reconstruction heads too.
All arms see the same target windows and clock budget in
updates. The arms differ only in which context lengths count
toward the gradient.

* **One** uses the latest message, controlling additional training.
* **Two** uses the latest two. Test on four to check transfer to
  an unseen number of messages.
* **Four** trains directly on all four.
* **Blend** uses one on half the examples and four on the
  other half of each batch, alternating rows.

Precompute the same four messages for every arm. Apply the
same adapter independently at each block. In every arm compute
all three forecast losses from suffixes of one, two and four
messages. Use a fixed one-hot mask per row before summation.
Exactly one context contributes gradients for each example.
This gives identical operations, target counts and update
counts. Check gradients on unused blocks and compare elapsed
training times. Interleave the four update loops in rotating
order to share hardware conditions. Use these matched schedules
as controls, without claims about hardware speed. The padded
work would be unnecessary in deployment.

Reuse F440 listener offsets with their 48 earlier IDs. Retain
only complete windows inside the listener's region at or beyond
ID 212,000,000. Keep F440's exclusion of 476 types, including
in the earlier 48 IDs. Permit a single line break in this
earlier context, blocking blank-line story boundaries across
all 72 IDs. Exclude any block beginning with the same eight
IDs as any evaluation block or extended F418 pilot block.
Take a PCG64 seed 4531 permutation of the surviving 1,751,626 offsets,
without replacement. Use the first 1,048,576 in order.
Each original 24-ID window was already seen by the F440
listener, and different sampled offsets can overlap.

One seed, 4,096 updates of 256 rows per arm. Use F440's AdamW,
gradient norm limit one, 128 warmup steps to .0002 and cosine
decay to .00002. Optimize the mean immediate eight-target
cross-entropy. Score the terminal models without checkpoint
selection. Hold the writers, output tables and reconstruction
heads fixed. No gradients pass to any of these components.
Keep the closed exam sealed.

## Evaluation

Use every F449 case and the exact donor pairs. Replay all
reference arms of the four selected writers before fitting.
Check the earliest-block signal on raw text as in F449.
After fitting each adapter evaluate the same seven layouts

* One, two and four compressed messages, giving two, four
  and eight reader positions.
* Four messages with the first two or first three pooled
  vectors exchanged. Keep every supplied literal fixed.
* The first three messages followed by the 16 most recent raw
  IDs, intact or with those three earlier summaries exchanged.

Include raw 2, 8, 16, 22, 32 and 64 positions. Reuse F449's
1,711 and 701 Early repeats. These less frequent targets
occurred only in the oldest half, outside all literal slots,
earlier target IDs and the donor. Also report the New slice,
with targets absent from both histories and earlier answers.
Keep delayed scoring after 16 visible IDs. No slice may
influence inference.

## Decisions

The primary question is whether Joint **Blend** is useful
at both short and longer lengths. Require the following
conditions on each of the two panels independently.

**Four-message use**

1. Save at least .02 bits per immediate target against the
   unchanged F449 Joint four, extra One practice read at four,
   extra One practice read at one, the last eight raw IDs,
   the displaced-three control and equally practiced four-message
   MeanB and Recent.
2. Retain at least a quarter of the full 64-over-16 raw gain
   when moving from the practiced One reader on one message
   to this reader on four. Test the excess over .25 times that
   raw gain. Using a separate reference keeps damage to
   single-message accuracy from artificially increasing the gain.
3. On Early repeat, save at least .20 bits against the same
   adapter on two messages and against displacing just the
   first two summaries.

**Single-message retention**

1. At one message cost no more than .02 bits extra versus
   the unchanged single and versus One practice on one.
   Require both upper bounds below .02.
2. Save at least .02 bits versus the last two raw IDs.

For every saving and for the excess require a positive paired
lower 95% bound. Call a missed point negative and bounds-only
misses inconclusive. Use F449's margins for four messages and
F428's tolerance on one. Draw 5,000 paired bootstrap samples
of donor pairs using PCG64. Check four-message and retention
results separately and jointly. Apply the same rules to
Joint Two, Joint Four and all three longer-context schedules
for Predict as secondary comparisons.

Separately test transfer from Two to four. On both panels,
the Two adapter read at four must save at least .02 bits over
itself read at two, over the One adapter read at four, and
over the unchanged four. Require the same .20-bit Early repeat
advantages as above, with positive lower bounds in all five
contrasts. Report all methods' mixed results using F449's
conditions of .02 bits saved over 16 literals, 22 literals
and exchanging the older summaries. Include all other costs,
especially the 16- and 64-ID full text references.

## Prerequisites and stopping

Bind F449's verified negative primary, inputs, scores and checkpoints.
Require exact F449 forecast replay for all seven layouts of
each selected writer. Reproduce F449's qualified raw history
and Early repeat gains on both panels. Check all offsets,
target alignment, pilot separation, masks and zero gradients
to unused messages. Check changed adapter weights after a
disposable update, frozen state, causal first forecasts and
decision boundaries. Stop on failed qualification.

At 1,024 and 4,096 updates, check each arm's practiced length
on the original 512 F418 pilots extended with their earlier
F348 text. Require at least .02 bits saved over exchanging all
messages with the example half a panel away. For Blend
require this at both practiced lengths. Stop on nonfinite data,
failed pilot or campaign end. Requalify any setup changes.
Verify terminal forecasts in a new process. Independently
audit the examples, exposures, costs, intervals and decisions
on CPU.
