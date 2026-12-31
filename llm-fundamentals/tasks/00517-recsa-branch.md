# F529 · Can a learned summary keep the correct branch alive?

With [F520](../00520-recsa-mining/README.md)'s stronger locator,
exhaustive search put the true group among eight choices 267 times,
but the mean-based tree managed only 199. [F526](../00526-recsa-keyprior/README.md)
can change which leaf wins once reached. Test the earlier decision
here. Can learned parent vectors steer a fixed beam toward more
useful leaves? Keep the existing reader and all leaf scores frozen.
This is a search test. The same leaf might still lose in the reader.

## Train on open training stories only

Use the same masked snippets as F520. Freeze its Hard checkpoint.
Use F441's 131,072 training pairs, 4,096 validation pairs, and
distractors from F520 training locations 300M to 310M. These are
distinct from the interrupted test stories. Use seed 5291 to form
1,024 training banks of 512 earlier mentions with 128 true and
384 distractor keys in random order. Reserve 32 further banks using
the held-out pairs and new distractor positions for validation.
Train queries correspond to the true keys in each bank. Every
level groups records using the existing F444 median split before
reading the query. A parent can see two child messages and the
number of leaves they represent. It cannot inspect the question
or its correct source. Each message is a single 128-vector.

* **Mean** is the exact original normalized sum for routing.
* **Weight** uses a learned score for each child, applying a
  two-way softmax with log-count priors. Combine the child vectors
  with these weights, starting from the arithmetic mean.
* **Residual** adds a shared two-layer correction to this weighted
  mean using the mean and absolute difference of the two children.
  The final projection starts at zero. Child order must not matter.

Use the same merger at each level. Carry unnormalized messages
and take unit vectors when scoring. Preserve singleton children
exactly. The objective at each internal level is cross entropy
for finding the branch that contains the source, using the frozen
masked query and cosine logits divided by .07. Average across the
eight nontrivial internal levels. Neither the probe locations nor
answer alternatives enter training.

Run each learned method on the same 16 passes of four banks per
update, 4,096 AdamW steps, peak .0005, warm up for 128 steps and
decay by cosine to .00005. Clip gradients at one, weight decay
.01. Evaluate at 0, 512, 2,048 and 4,096 steps. Use terminal
weights. Stop an arm on nonfinite values or held-out loss >125%
of Mean at 512 or 2,048, and report instability.

## Compare at a fixed beam

Use F520's existing 384 open 16K Gap probes with 245,130 eligible
remote positions. Reproduce its partitions and original width-eight
search. Replace only internal messages, including in ragged trees.
The last comparison always uses the original leaf vectors. Charge
all visited nodes including carried singletons. Report total scores,
the 384-way count reaching the aligned group among eight finalists,
top-one hits, exact locations and overlap with the supplied-address
reader successes. Show how often the tree retains the best-scoring
leaf of the full scan. Exchange the learned branch representations
between siblings while retaining the real leaves as a damage test.

The primary test asks whether Residual recovers ≥15 of the 68
missing shortlist hits net, with a positive lower 95% paired bound,
loses at most five top-one hits and spends no more than 2% extra
scores. A point miss is negative, a bound miss alone inconclusive.
Apply the same check to Weight as a secondary test. Use 5,000
paired draws of stories, seed 5292. Charge training, construction
and stored data separately. No end-to-end speed claim.

## Setup and audit

Bind F257, F441, F520 data and weights. Require all 199 shortlist
and 126 first hits under Mean, all archived path counts and the
exact scan. Check supplied positions and damaged probes in the
scorer. Verify initial averaging on both odd and complete trees,
order symmetry, unchanged leaves, a real update and preserved locator
weights. Require ≥95% success on 32 direct self-queries from an
exhaustive walk. Verify fresh checkpoint replay. Independently
reconstruct training membership, tree decisions, costs, intervals
and outcome on CPU. Stay on open data.
