# F485 · Can one head learn a new route while the reader stays still?

In [F461](../00461-recsa-address/README.md)'s preliminary first
arm the supervised head opened 168 of 256 correct groups across
interruptions at 4K. It recovered 34 strict pairs, but the model
lost intact recall and ordinary prediction quality. Its offset
control and verification were pending at registration.

Protect all weights outside the supervised query and key maps.
The existing output computation might already know how to use
the evidence if the head learns to find it. Alternatively it
might need new value and output projections or changed features
in earlier layers. Test the smallest intervention first.

## Change the set of trainable weights

Use F461's exact F435 LearnedLong start, F446 ordinary plus
upweighted repeated-name loss and .02 auxiliary loss, training
stream, partial labels, optimizer, rate and validation schedule.
Run Address with the true label and Offset with the bit-6 flip.
Keep rows 0 through 63 and 256 through 319 of the final QKV
weight trainable, 32,768 parameters in total. Count the exact
fraction in the report. Freeze all other entries and the pooling
modules. Use the original AdamW optimizer with no weight decay
and clip the trainable gradient at one. Keep the full QKV tensor
with a gradient hook that zeroes excluded rows before clipping.
No optimizer state from earlier training. Check the full excluded
parameter complement and both optimizer moments at every saved
checkpoint. Zero drift required.

Keep the same four-layer attention at inference. No location
targets in deployment. Continue to evaluate the existing Plain
from F446 and use the same two controls for the decision rule.
The true and displaced labels within the new runs isolate the
address intervention. Plain also differs in trainable capacity.
Treat any comparison with F461 full adaptation as descriptive.

## Decisions

Apply F461's thresholds unchanged on the same endpoints.
Mechanism needs 64 interrupted 4K openings by this head, 32
more than both controls, and ten more strict pairs with positive
paired lower bounds. Practical recovery additionally needs 32
interrupted pairs, 90% retention on the original set and intact
4K, and at most .03 bits added on ordinary 4K text against
both F435 LearnedLong and F446 LearnedIntact. 16K extension
requires 20 pairs, ten more than both controls and positive
paired lower bounds. Use 5,000 paired 95% percentile bootstrap
draws with F461 seed 4352. Point misses are negative. Uncertain
bounds alone are inconclusive. Use one seed and open questions only.

Before training replay both references and the F461 address
tests, check mask orientation, finite updates, attention and
loss parity before freezing, and state isolation. Halt for
any changed protected parameter or moment, missing reference,
nonfinite gradients, or validation above four bits. Replay all
validations and terminal forecasts as in F461. At each checkpoint
independently count updated entries on CPU. Audit all decisions.
