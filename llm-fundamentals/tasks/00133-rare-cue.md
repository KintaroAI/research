# F00145 · Can pooled history return one digit?

**29 December 2026** · [Report](../00145-rare-cue/README.md) · [Admission rules](00133-rare-cue.json)

[F143](../00143-crossed/README.md) returned a 128-byte digit at
97.27–100% over three delays. Does the same architecture need a
second lookup for an isolated cue? Test recall before designing
a new reader. A weak exact reader could make a pooling failure
impossible to diagnose.

## Inputs and controls

Use the four-layer byte models in F143 from scratch. Always use a
2,048-byte context of 16 blocks. End each input in a fixed question
mark to remove variation in the query. Score only the final position,
using tied logits 48–55 to predict digits 0–7. Apply cross-entropy
before each update. No query metadata or feedback from held probes.
Keep the closed exam sealed.

Fit four separate tasks. Replace 128, 16 or 1 contiguous uppercase
filler bytes in block 1, 5 or 9 (one-based), with equal frequency,
by copies of the answer. In the fourth task also put one random
digit in the block immediately following the singleton, within the
same final-query remote range. This distractor stays fixed over
eight answers. Include coincidences to preserve exact balance.
Report separate results on the seven conflicting answers per set
including how often the reader chooses the decoy. Draw each offset
uniformly from placements fitting inside the chosen block.

Each update contains all eight alternatives in shuffled order sharing
the entire 2,048-byte input outside the cue. Use fresh fillers each
step. Reuse the same draws across arms and tasks at each start.
Score on 64 held sets per distance (512 answers, 448 conflicts on
the decoy task). Balance the decoy digits over sets at each distance.
Use the same probe across starts. The independent unit is a filler
set, with paired answers and fits. Save predictions by set.

| Reader | Projections | Attention |
|---|---|---|
| Dense | dense | exact causal |
| Exact | crossed | exact causal |
| Cross | crossed | previous and visible current block plus pooled ranges |
| Local | crossed | same but zero remote slots |

Exact uses Cross channels and weights at initialization, changing only
the attention rule. This controls for Dense having more weights. Local
starts from those same weights. At the end also erase the summaries
of trained Cross. Four Local layers can reach only the final five
blocks. Matched alternatives imply precisely 1/8 accuracy overall per
distance for any reader restricted to that suffix.

## Setup before main fits

Use BF16 Flash SDPA on the RTX 3090, FP32 parameters, width 256,
four heads. Check F143's reference contractions and gradients, causal
suffix edits including block boundaries on the actual GPU, and
identical initial packed parameters. Check all groups of the actual
pilot and main probes through the eight-logit readout with the first
digit as oracle. Require perfect recovery, 0% after rotating the
answer digit, exactly 12.5% from the matched suffix, and zero correct
when copying a conflicting decoy. Require 64 full sets per distance,
all eight labels per set, no overlapping train and held filler
suffixes and count every disagreement. Recheck any change to data,
architecture, scoring or device.

Before admission qualify the task on a separate Dense pilot (1450,
probe 145900). First use 480 updates, twice F143's budget for a
thinner signal. Require at least 90% per task and distance including
the conflicting subset, using F143's acquisition floor. Test the
decoy task first. Stop that pilot on a failed cell. If Dense misses,
preserve it, then try one registered simpler setup for **all** arms
and tasks. Center both runs of digits inside their blocks (round down),
use 960 updates, fresh pilot seed 1453 and probe 145903. Record the
change in positional uncertainty and budget together. No pooling
comparison on the abandoned setup. A second miss blocks the study.
Do not relax the floor or continue after a broken measurement.

## Comparison and decision

Use the first qualifying setup. Main seeds 1451 and 1452, probe
145999. Use NumPy generators keyed by seed + 145000 for training
data. Run both Dense starts first and stop if either fails its
acquisition floor. Then fit Exact, Local and Cross, reversing their
order for the second seed. No tuning per arm. Use F143's fixed 0.001
AdamW, betas 0.9 and 0.95, decay 0.05, gradient clipping at 1.
Stop on nonfinite values or a shortcut. Score the held probes at
initialization and the fixed final checkpoint. Record progress every
40 updates, synchronized training time excluding probes, parameter
count, projection and attention work and the pooling overhead. Make
no long-context timing claim here.

Success requires Cross at least 90% for every distance in all four
tasks including conflicting decoys on both starts. Require Local
and erased Cross at 12.5% overall per distance. Credit a material
failure to the restricted attention path at this budget only where
Exact also reaches 90%, Cross misses 90% and the paired Exact lead
is at least ten percentage points on both starts at that difficulty
and distance. To infer a loss from thinning also require Cross to
pass the repeated baseline there. Compare clean and contested singles
separately. Smaller or inconsistent misses are inconclusive for this
diagnosis. Check the scores from saved checkpoints with a separate
data and scoring implementation. Retain all attempts. Limit the study
to one comparison, two main seeds per arm and 90 minutes from lab
start, within the parent campaign. Leave new retrieval mechanisms
for a separate decision.
