# 00012 · Can earlier errors choose which language model to read?

**2026-12-27** · [Experiment F00025](../00025-two-paths/README.md)

## Motivation

In [C17](../../column/00017-order-branches/README.md) both tables could survive while the selector
failed. [F22](../00022-tiny-experts/README.md) lost over 1.6 Shakespeare bits per byte when the same
models learned TinyStories. First establish whether we can reliably choose between two complete
frozen snapshots without a boundary signal. If this fails, do not assume a smaller private branch will help.

## Freeze the experiment

Take the original and final models from the dense and 2,000-individual-unit F22 runs. Use exactly 32,768
target bytes of new validation text per corpus, skipping the 65,537 previously probed bytes. Start one
continuous stream with a fixed newline input, each next input is the observed byte. Alternate corpora in
paired variable lengths, in both starting orders and at three typical scales of 32, 128 and 512 bytes.
Draw per-pair lengths uniformly from half to 1.5 times the scale. Use the same length for each corpus
in the pair, truncating the last pair. The control streams use the same texts with no mixing.
Use 128 isolated input positions as in training. The positional counter resets every 128 bytes even
inside a visit. Neither model nor selector resets at the true switches. Use no old training data,
domain labels or knowledge of the true duration for selection.

Each byte's prediction uses only observed inputs. Once the actual result arrives, update relative
likelihoods for the next byte. Test the following fixed policies on identical cached probabilities.

- Always the first snapshot, always the second, or always an equal probability mixture.
- Choose the model with the smallest total loss over the latest 16 **completed** forecasts.
- Carry two probabilities forward by dynamic programming. Start at half each. Multiply by each
  forecast's probability of the observed byte, normalize, then transfer a fixed 1/256 of each mass
  to the opposite model. For the next byte use either the larger branch alone or the predicted mixture.
- A diagnostic reads the matching snapshot by the true source. This choice is unavailable to a model.
  It may do worse than the alternatives if the other model predicts some spans better.

## Decisions

Test exact filtering on an enumerated short sequence. Changing a future result must never change
the present or earlier prediction weights. Stop on any inconsistency, nonfinite score or data slice
overlap. Report per-corpus bits per byte (BPB) on actual next bytes and gap to the source choice.
Also measure use of the expected snapshot by age since switch and changes inside visits. Count every
byte, including mistakes just after a switch. Training seeds stay as in F22. Both models must score
every byte even for hard selection.

Prioritize a smaller private branch if, at scale 512, the dynamic mixture costs at most 0.15 BPB
above source choice on **each corpus in each order** and beats the fixed half mixture by at least
0.05 BPB overall in both orders for the individual-unit model. Shorter scales are stress tests.
Do not tune the transition probability or window on these results. Success establishes selection
with two saved full models, leaving online discovery, storage and learning open.
