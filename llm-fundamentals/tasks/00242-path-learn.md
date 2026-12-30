# F254 · Can native 16K training recover both text and recall?

[F249](../00249-path-length/README.md) found near-zero paired
recall at 16K even for Dense. [F252](../00252-path-position/README.md)
found the same failure when only the pilot position codes moved.
No position rule qualified there. Extend training using native
absolute positions, then requalify the task. Keep the closed exam
sealed. No 32K tests, learned routing, extra fits or tuning.

## Matched training

Load both 5,000-step starts used in F249. Continue Dense from
[F231](../00231-fold-tune/README.md) and native Recent from
[F238](../00238-recent-tune/README.md) for exactly **1,000**
updates each. One contiguous 16,384-byte prompt per update with
all next-byte targets weighted equally. The total update batch
matches F231 and F238. Use the same real bytes and order for
all four fits. Train Dense then Recent at 1461 and reverse
the order at 1462. Evaluate only the final checkpoint.

* Use the F146 training stream only. From the 100,000 consecutive
  nonoverlapping 16K target windows, remove any touching F231
  and F238's 8K continuation targets from either start. Walk a
  NumPy generator permutation of all 100,000 with seed 254 and
  take the first 1,000 eligible indices. A bridge byte supplies
  the last label. These data can have appeared in F157.
* Train all parameters. Keep original position codes, query and
  key normalization, differentiable F238 Recent attention and
  F231 training precision. BF16 autocast, FP32 trainable weights,
  loss and tree reductions. Use fresh AdamW each time, betas
  0.9 and 0.95, weight decay 0.05 and gradient norm clipping at
  one. Ramp from zero to 0.00003 in 100 steps and hold.
* Pin the input checkpoints and verify exact schedules and
  data hashes. Recover F249's original BF16 8K ordinary losses
  and 16K Dense failure on those same tails. Check the real
  16K training path, including sacrificial optimizer updates,
  gradients, causal edits and visible changes. Check spelling
  score reductions on separate pilots. Follow the
  [setup gates](00242-path-learn.json) before any fit.

## Dense first, then test the trained tree

Use the identical [F249](../tasks/00237-path-length.md)
16K report, including 128 paired names and all 32 ordinary
text tails. Use the unchanged F244 BF16 all-position kernels.
Score native Dense on both starts first. Compare with the
matched F249 8K and 16K Dense results. To qualify at 16K, each
start must win at least 64 strict pairs with positive median
influence and stay within 0.05 extra bits per byte of its own
original 8K average. Missing this target is negative for Dense
recovery and inconclusive for 16K search. Skip the longer
Recent and Key4 report scores in that case.

Once both qualify, compare Recent and Key4 using the same new
Recent weights. Key4 opens four paths only in layer four. No
hints, retrieval training or changing the budget. Keep F249's
three conditions on each start. Require Key4 to win at least
80% as many pairs as trained Dense with positive median effect,
improve by five percentage points or more over trained Recent
with a positive lower 95% bound, and cost at most 0.005 bits
per byte over trained Dense. Report the always-pooled subset
descriptively. Use F249's 5,000 paired bootstrap draws at seed
249. Text windows have overlapping histories.

Independently score all three readers' original 8K **text**
windows on each start even if Dense fails to qualify at 16K.
Require each average to regress at most 0.01 bits per byte
from its own F249 8K baseline. Require all 16K and 8K targets
for success. A measured miss is negative. The 8K check cannot
establish retention of 8K name recall.

Save weights, schedules, per-step losses and gradient norms.
Reload the terminal checkpoints in a fresh process. Independently
recompute the scores using alternate FP64 reductions within
1e−6 bits per spelling and 1e−8 bits per byte per window.
Recount decisions on CPU. Stop on nonfinite values, a failed
prerequisite, inconsistent evidence or ten GPU minutes across
preflight, training and scoring. No additional experiments.
