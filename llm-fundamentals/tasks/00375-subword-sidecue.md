# F387 · Use the supplied quote to repair a missing continuation

The [F381](../00381-subword-traverse/README.md) pilot placed over
97% of the exact eight-subword queries in the right passage. Supplying
the address revealed all eight following IDs in only 511 of 4,096
cases. Can the known quote help restore a neighboring leaf after
it has already selected the branch?

## Intervention

Freeze the [F357](../00357-subword-bitdepth/README.md) Three
writer, 192-byte wire, expansion and text decoder, plus the F381
greedy router. Repeat the same task and exact alignments. From one
128-ID packed root and one eight-ID query descend the selected path.
Keep the recovered 16-ID parent, first leaf and second leaf. Correct
the second leaf by adding a small residual before its ordinary
decoder. No extra state is written with the root.

* Side has four inputs. Give it the three recovered packets and
  the frozen encoding of the supplied quote.
* Self receives exactly the same first three packets. Repeat the
  recovered first leaf in the fourth position. This trains the same
  capacity to denoise without a clean side channel.
* Unchanged uses the original decoder without the residual.

Each packet holds 512 real values. Standardize each input coordinate
on the training records of its own kind. Use one hidden layer of
2,048 with GELU and a 512-value output divided by 16. Initialize
the output layer to zero. Round the corrected leaf to FP16 before
decoding. The quote is supplied by the user and only holds the first
eight IDs. Its last subword can end inside a word.

## Data and training

Use F381's 131,072 training records from F257 and all eight aligned
positions in each. Expand the actual three-bit messages. Train with
known addresses. Neither archived children nor decoded subwords enter
the repair head. The only direct source input is the eight-ID quote
for Side. The target combines cross-entropy on the following eight
IDs and 0.5 times cosine loss to the corresponding frozen source
encoding. Average cosine over the two 256-coordinate vectors. This
combines text recovery and a latent target. The target encoder stays
fixed throughout.

Initialize both heads identically, seed 3871. Use the same four
independent permutations of all 1,048,576 pairs, seed 3872, batch
256. Train 16,384 updates per head with AdamW, 500-update linear
warmup to 0.0005 and cosine decay to a tenth, gradient clip one.
Check known-address accuracy at 0, 500, 2k, 4k, 8k and 16,384.
Stop the fit if it is over five percentage points below the
unchanged ID rate at both 2k and 4k. Limit each fit to 1,200
seconds and both fits together including training data generation
to 3,200 seconds. Any incomplete fit makes the primary comparison
inconclusive. Stop on nonfinite values.

## Read, controls and decision

Run only after F381 passes. Use the same [F348](../00348-subword-gap/README.md)
first 512 pilot stories and 8,192 open report stories. Use all
65,536 questions. No closed exam. Compare Side, Self and Unchanged
after live one-path F381 routing. Repeat with true addresses. Keep
all quote encodings and answer candidates independent between
queries. Do not supply previous answers.

Two controls use the fitted Side head at the correct address.
Give a quote from another story at the same position, or replace
the stored root with another story while keeping the original quote.
Rotate donors by half the panel. Separate these controls from
changing the search query. Report location, jointly correct location
and exact eight-ID answer, answer ID accuracy, and exact answers
alone. Include exact repairs and exact answers lost. Price the root
and shared checkpoints separately, retaining F381's same-price
literal prefix and lossless Huffman comparisons.

Require all of these paired lower 95% bounds.

* Side raises joint accuracy by at least one percentage point
  over both Self and Unchanged after routing.
* Side raises routed answer ID accuracy above Self.
* With the address supplied, Side improves exact answers over
  both wrong-quote and wrong-root controls.

Use 5,000 paired resamples of complete stories with seed 3871.
One start and a reused open panel limit generalization. This tests
conditional repair with the exact stored phrase. It cannot show
whether the same quote would predict an unwritten event.

## Prerequisites

Bind F381 and all inputs. Reproduce its final pilot choices,
511 exact opportunities and hidden read from packed roots.
Check the training schedule, target isolation, finite gradients,
zero-output identity for both heads and exact invariance to a
different supplied quote for Self. Detect query swaps in Side's
features and verify independent addresses against full expansion.
Check the decoder remains frozen. Verify final reads and training
inputs in a fresh process. Recount decisions, controls, schedules,
literal comparisons and paired bounds independently on CPU.
