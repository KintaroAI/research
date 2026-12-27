# 00033 · Can recent errors resolve conflicting endings?

**2026-12-27** · [F00046](../00046-endings-in-context/README.md)

[F00042](../00042-small-networks/README.md) trained 20,000 private predictors
on Shakespeare (S) and then GPT-4 TinyStories (G). On 6,892 Shakespeare test
positions, G training included exactly the same eight characters but never
this next character. Those positions lost 2.2904 bits per character. A longer
history of prediction errors might identify when to trust the old weights.
How much of that loss can we recover? Could cheap counts do as well?

## Frozen predictors

Use CPU inference only. Load the F00042 seed 2742 bank after four S passes
(S4) and after four more on G (G4). Keep the same four-character routing
table and eight-character inputs. Reconstruct the order-four count table
from those same eight passes, with 0.1 added per possible answer. Freeze
all three throughout. No replay, updates or new training.

Compare **G4 alone**, **Counts alone**, a **Static** equal probability
mixture of S4 and G4, the **Pair** of S4 and G4 with causal weighting, and
a **Hybrid** with Counts in place of S4 under the identical rule. Report
S4 alone as a reference. Mix probabilities before scoring. Report storage
and per-character model and table reads.

For each adaptive pair use the [F00025 filter](../dev/two_paths.py) with a
starting G4 probability of 0.5. Score the current character using the prior,
then update the posterior from the likelihoods of this observation. Apply
a symmetric switch probability of 1/256 for the next target. Each pair
uses only its own past evidence. No source, splice, group or clock signals.

## Continuous histories

Use the F00033 normalized open SG streams, first S and first G, at visit
scale 512 and then 64. The orders mirror the source assignments and reuse
the same texts. Keep the natural eight-character window across every
boundary. Burn in only the first eight characters of each 131,072-character
stream as context, then score all 131,064 remaining targets without resets.
Recompute predictions on the actual continuous stream.

Report mean bits per character overall and by source. Compare the first
eight targets after true switches with later targets, and distinguish
same-source visit boundaries. Keep all seams in the overall decision.
For the Shakespeare subgroup analysis only, exclude windows where the
eight inputs and target cross a visit boundary or a shuffled 128-character
block boundary. Count every remaining position in one F00042 group.

* The assigned network had no G updates.
* Only the assigned network overlapped, with no matching four-character ending.
* The four-character ending appeared in G training but the eight did not.
* All eight appeared, without the observed answer.
* All eight appeared, including the observed answer.

Compute these groups after prediction. Report group sizes, losses and
changes, including any loss on compatible answers. Differences between
groups may reflect frequency and difficulty.

## Decision and stopping

In **each** long-visit order, require Pair to save at least 0.02 bits per
character overall against Hybrid to justify saving a neural snapshot.
Separately test whether Pair recovers at least half of the positive loss
from S4 to G4 on the fourth group in each long stream. Compare using the
same intact positions for all three scores. No positive loss means the
recovery hypothesis cannot be established. Short visits are a stress test.

Before the streams, check archive hashes, data and routing identities and
reproduce F00042 pure-probe means for S4, G4 and Counts within 0.00001
bits per character. Stop on any failed check, nonfinite score or evidence
of a noncausal prediction. Finish both long orders. Skip short visits if
neither long order shows an overall gain for Pair over G4. Report omissions and
failed comparisons. No tuning. A win assumes access to an old snapshot
saved at a known training boundary. This test cannot discover that boundary.
