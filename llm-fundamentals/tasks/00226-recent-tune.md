# F238 · Does the recent-first tree keep its distant names while learning?

[F230](../00230-forest-frontier/README.md) found that Recent kept
113 / 103 far pairs on shifted prompts. On scattered stories
[F234](../00234-forest-window/README.md) found 85 / 87, just
below the 80% Dense goal. [F231](../00231-fold-tune/README.md)
improved Fold128 byte prediction quickly and still missed all four
far targets. Test whether changing where detail survives during
training can secure both ordinary loss and paired recall.

## One training change

Replace the sliding Fold128 groups with the F230 Recent forest
at every layer. Retain the current causal 128-byte block and
one, one, one and four exact preceding blocks respectively.
For n older blocks construct complete binary nodes by averaging
adjacent pairs of keys and values. Each node has 128 entries.
Split the newest splittable root repeatedly until covering the
prefix with bit_length(n) nodes. Give each entry an attention
bias of log count. Build the nodes once per layer per forward.
They are causal within the prompt. Rebuild them when weights
or input change. This is the same attention budget as Fold128.

Run only the two Recent continuations on one RTX 4090, starts
1461 then 1462. Reuse the F231 Dense and Fold128 trajectories.
Keep its final F157 Dense initializations, AdamW with fresh
moments, learning rates, all 5,000 updates, 2 × 8,192 targets
and identical shuffled real training data. Use the same graph
capture, BF16 training, FP32 weights, loss and accumulation
of pooled vectors. Check the exact schedules against F231.
Train every parameter on ordinary text alone. Do not use a
full attention layer in training. Keep the closed exam sealed.

## Measurements and decision

Evaluate at 0, 500, 2,000 and 5,000 steps using F230 FP32
inference. Score 32 F223 ordinary passages and the same shifted
and scattered 8K probes as F231. For each of 128 paired stories
per gap, compare the two complete conditional spellings in both
contexts. Strictly prefer the matching spelling both times to
win a pair. Score medium and far separately for each probe.
No selection of steps, layers or inputs by outcome.

**Primary** at 5,000 steps requires all of the following for
Recent with its own attention on **each** start.

1. Improve ordinary loss by at least 0.005 bits per byte over
   initial Recent with a positive lower 95% paired improvement
   bound. Also stay within +0.030 bits per byte of both initial
   and continued Dense as in [F231](00219-fold-tune.md).
2. Retain at least 80% of the greater of initial and final
   Dense's paired counts and positive median spelling influence
   in each of four cells. Require an absolute gain over initial
   Recent on any far cell that missed the initial Dense gate.
   The initial and final Dense controls must reach at least
   80 pairs with positive median influence in all cells.

**Separate diagnostic.** [F233](../00233-fold-depth/README.md)
restored full causal attention at just the fourth layer of Fold128.
Apply the same intervention to Recent at initialization and 5,000.
Use precisely the same weights as the native reader at each point.
Check the FP32 full last layer on the original untrained-for-Recent
weights before interpreting the trained intervention. Require at
least 80 pairs in every cell and positive median influence in this
initial control. Report the change against native at both times
and against the frozen intervention. This quadratic diagnostic
cannot rescue the primary decision. Recovery would show information
is accessible with a different read. Failure could reflect altered
representations or incompatibility with the new read.

Report wins, losses, correct-name cost, median half change in
spelling log odds and text loss. Compare terminal Recent with
its initial values and both continued controls. Use F231's 5,000
paired resamples over passages or whole stories, stratified by page
for the scattered stories. Intervals describe fixed models. Record
update time and allocation as diagnostics on this implementation.

## Setup, stopping and verification

Pin F231 verified curves, source, weights, input hashes, batch
orders and held-out fixtures. Reproduce both F230 and F234 Recent
scores at the start, allowing small cross-GPU differences on F234.
Check the full last layer against direct Dense attention on its
actual inputs. Verify future edits and visible changes. Compare
BF16 Recent attention outputs and separate Q/K/V gradients with
explicit FP64 grouping at both exact window sizes. Check disposable
optimizer steps, learning rates and clean resets. Stop before
training if a [numerical gate](00226-recent-tune.json) fails.

Reload all saved states and independently verify every new passage
and candidate score within 0.000001. Audit outcomes, paired changes
and decisions on CPU. A setup, control, verification or nonfinite
failure or a run exceeding 40 minutes after admission is inconclusive.
A qualified miss is negative. No retries or other training arms.
