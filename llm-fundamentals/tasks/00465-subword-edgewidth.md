# F477 · How much bandwidth does an internal tree edge need?

In [F469](../00469-subword-bitmerge/README.md) the tree with
two 28-bit children missed its practice-matched controls.
Direct access to both spans before the same 28-bit output
saved about .028 bits per prediction over the tree. Vary the
intermediate width and precision independently to see whether
a compact intermediate code can approach the direct result.
Keep the closed exam sealed.

## Design

Use a two-by-two comparison of binary or FP16 intermediate
messages, with 28 or 112 coordinates per child. Keep two
children, two adjacent 48-ID spans and the 28-bit hard root
in every tree. The two-position receiver and 14 literal
suffix IDs stay unchanged in form. Compare each design
with its own practice-matched controls. Use the identical
F469 setup, one seed and identical training examples.

* **Bit28** is F469 Tree. Reproduce its training-matched
  Latest and Broken, Direct and their original evidence
  from the archived terminal weights. No refitting.
* **Bit112** adds 84 coordinates to each binary child.
* **Soft28** sends each child's 28 tanh values in FP16.
* **Soft112** sends its 112 tanh values in FP16.
* **Direct** gets F469's 12 continuous features from the
  two spans without child messages. Add matched Latest
  and Broken training controls in its own architecture.

For each new condition and control initialize with the F463
JointBit child and receiver, and the F469 merge weights at
step zero. Keep the child projection for its 28 original
coordinates in its original batch geometry. Add another
linear map from the same layer-normalized hidden vector for
coordinates 29 through 112, with default PyTorch initialization
at seed 4775. Add a zero-initialized projection from the two
sets of new coordinates to the parent's 512 hidden units.
Sum with the original pre-activation before GELU. Keep the
.25 residual from the **signs** of the newest child's first
28 values for all variants. Initially every fit must emit
the original latest F463 signs. Round soft messages to
FP16 during both training and evaluation. The parent uses
the values through the same BF16 linear layers as before.
All hard sign operations retain F469's straight-through
gradient, including those on the residual.

For every new tree train on real pairs, duplicates of the
latest span throughout (Latest), and the older span from
the row half a batch away during training only (Broken).
Apply the same interventions for the two new Direct fits.
Match parameters, optimizer and data within each design.
Freeze both language models and F440. Reuse all 2,097,152
F469 windows in order. Each of 11 fits gets 8,192 batches
of 256 with F469's AdamW, gradient norm limit one, peak
.0005 after 256 updates and cosine decay to .00005. Minimize
next-eight cross-entropy and use terminal weights. Require
.02 bits saved over whole-root displacement on 512 pilots
at steps 2,048 and 8,192. Stop on failure, nonfinite input,
loss or metric, or campaign end. No depth transfer here.

## Cost and scoring

Reparse actual fixed-stride bytes before every evaluated
merge. Count both child messages together as 7, 28, 112
and 448 bytes in Bit28, Bit112, Soft28 and Soft112. If
retaining the root packet too, add 28 bytes to each.
Direct requires no stored child messages but consumes
12 input features of width 256 in FP16, also needed by
the trees. Report model and receiver costs separately.
Always serialize and reparse the same hard 28-bit root
and last 14 literal IDs as one 28-byte record. No hidden
per-example tags or offsets. Contrast a 28-byte Huffman
suffix with six-bit count using its actual reader positions.

Use the exact F469 F348 and shard 44 panels, each with
8,192 examples. Score eight next subwords before revealing
each target. At inference displace only the older source
by half a panel. Test all variants, including the matched
controls. Also quantize each soft model's serialized children
to signs without retraining for a diagnostic of magnitude
dependence. Include the effect on the root's Hamming
distance and report saturation (fraction of coordinates
at absolute value at least .99). Direct lacks child edges.

Reuse the F469 two-leaf Old and New masks without model
access. Old targets appear only in the older 48 IDs, are
absent from the donor span and earlier answers, contain an
ASCII letter and occur at most 400,000 times in training.
New excludes the entire 110-ID history, donor span and
earlier answers. Resample whole donor pairs in 5,000 paired
bootstrap draws with F469's seed 4694. Use the same two
open panels to isolate architecture. Neither is a new
replication.

## Decisions

The primary test is Bit112. Each architecture must add useful
history by passing the F469 two-leaf controls in each panel.
Require at least .02 bits saved over Raw16, .01 each over
Original, its own Latest, its own Broken and older displacement,
and .10 on Old targets against its own Latest and displacement.
All lower 95% bounds must exceed zero. Apply this test to
Direct too, replacing the other architecture's controls.

To approach Direct each new tree must also save .01 over
Bit28 with a positive lower bound and incur a cost penalty
versus Direct strictly below .01 at the upper paired 95%
bound on each panel. Require Direct itself to pass the
matched controls before claiming it a useful reference.
Use the same criteria for both soft designs as secondary
comparisons. Point misses are negative and bound-only misses
inconclusive. Report all comparisons. No substitution for
a failed primary.

Report separate paired effects of width at each precision
and of precision at each width. Include changes in the
savings over both Latest and Broken as well as absolute
cost. Compare every method with Huffman, including Direct.
Cross-width results combine bandwidth with parameter count.
The test cannot establish that any one component alone
caused a width advantage.

## Setup and verification

Bind to F469's verified outputs and checksums. Reproduce
the Bit28 and Direct packets and costs on both panels from
their saved weights before fitting. Verify the original raw
older evidence floor of .02 overall and .20 on at least
200 Old targets over the shorter suffix and .20 on Old over
displacing that span, all with positive lower bounds. Replay
Huffman bytes and costs. Check identical practice, frozen
weights, initial hard signs, gradients and causality.
Test serialization and one disposable update for every new
fit. Stop and requalify failures before proceeding. Verify
terminal outputs in a fresh process. Independently audit
bytes, costs, logs, paired intervals and decisions on CPU.
