# F418 · Can one Transformer use another's messages to predict actual words?

[F388](../00388-subword-transferread/README.md) found that adding
a hidden-neighbor objective to copying made touching fragments
easier for a new reader to order. The effect almost disappeared
with gaps. A reader that knows the correct order should be able to
use an informative message to predict what follows. Does this work
with a separately trained language model, without the writer's
decoder, direction labels or a list of possible continuations?

[F293](../00293-subword-prefix/README.md) found that adapting
eight roots to prefix positions helped less than keeping recent
words. F418 changes the question to one much shorter message
with an immediate prediction. It tests whether the new training
objective helps even at this short distance.

## Keep the two Transformers frozen

Use the open F257 TinyStories corpus and the frozen four-layer,
256-wide [F258](../00258-subword-dense/README.md) reader. Compress
16 subwords to two vectors. Only these 512 FP16 numbers can cross
from a source to a new adapter. Pass its two outputs into the
reader as two input positions. Predict the following eight real
subwords, revealing each only after scoring it. No auxiliary
reconstruction or ranking supervision for the adapter.

* [F327](../00327-subword-sibling/README.md) **Copy** learned to
  reconstruct 64-ID passages with eight random substitutions.
  **Sibling** also predicted a hidden piece on clean text.
  **Shift** did the same with the target from a different passage.
  This controls for adding a target and computation. All three
  and [F354](../00354-subword-relative/README.md) **Split** used
  F314 Eight and the same 8,192-update reconstruction schedule.
  Split adds direction and contrastive practice. Take only the
  first merged pair for this 16-ID input. Discard all prediction
  heads and all target networks.
* **Pool** gives the frozen F258 mean embedding of the first 15
  IDs and the embedding of the last. **Last** gives the final
  two F258 embeddings. **Blank** supplies the same embeddings
  of IDs 0 and 1 on every row. Each uses the same trained adapter
  architecture as the trees, with the same precision.
* **Full** reads all 16 literal subwords through F258. **Tail**
  reads just the final two. Neither gets an adapter. Full costs
  more reader positions. Both use fewer bytes than a tree.

Use one fresh, identically initialized adapter per trainable arm.
Flatten the message, layer-normalize, apply a 512 by 512 linear
layer, GELU, a second such layer, then normalize each 256-vector
and rescale by the RMS of F258's text embeddings. Use seed 4181.
Use [F379](../00379-subword-arrange/README.md)'s 262,144 training
windows, four passes in its archived order. Take positions 40–55
as source and 56–63 as targets, zero-based. Use 4,096 AdamW updates
of 256 rows, warm up 128 updates to 0.001 then cosine to 0.0001,
F379 optimizer and clipping. Train on average cross entropy over
the eight outputs. Check finite losses at least every 512 steps.
No checkpoint selection or tuning. Stop on failed qualification,
nonfinite loss or exhausted time. One GPU, one seed.

## Make a swap that preserves the join

Use [F348](../00348-subword-gap/README.md)'s 8,192 open report
stories in arrival order after 512 pilot stories. Take positions
80–95 as source. Score subwords 96–103 and separately 112–119,
with all actual earlier IDs from 96 on visible when scoring the
delayed read. The latter asks whether the message still matters
after 16 visible pieces. Also report loss on the first token,
on immediate IDs absent from the source and on strict passages
with no ID shared by source and immediate targets.

For sources sharing the last two IDs, rotate complete messages
to the previous row in each group, in arrival order. This keeps
the last two subwords exactly, forcing any difference to come
from earlier evidence. Reuse each true target and recent history.
Single-member groups are ineligible for this comparison. Report
loss differences overall and restricted to immediate targets
occurring in neither the actual nor the exchanged source. Also
exchange messages across the full panel by a half-panel roll.
The exchanges use no continuation to choose the donor.

## Decide before training

The primary comparison tests **Sibling**. For immediate targets
require at least .02 bits per subword saved over Copy and Shift
separately, over Blank and over swapping Sibling within
identical endings. Require a positive saving over Copy on
the strict no-shared-ID passages, and over the matched swap on
targets absent from both sources. The .02 margin follows F348's
minimum useful pilot improvement. Require all six paired lower
95% bounds positive. Call a point miss negative and a bound-only
miss inconclusive. Score Split separately against the same controls.
For a distinct practical test require a passing writer to save
at least .02 bits per ID with positive lower bound against each
of Last, Tail and Pool. Include Full as a reference and report
the fraction of Full's advantage over Blank retained. Neither a
passing probe nor a passing practical comparison establishes an
emergent vocabulary or a total memory or speed benefit.

Use 5,000 paired bootstrap draws, PCG64 seed 4182 for individual
stories. Use 4183 for the groups of matched endings, drawing whole
groups and pooling eligible ID totals on each resample. Report
the registered point and marginal intervals with no tuning on
the report set. Reused open stories and earlier model selection
limit generalization. Keep the closed exam sealed.

## Admission and replay

Verify source fingerprints, shared training inputs, schedule
and artifact hashes. Require 8,192 distinct source windows,
at least 1,000 strict no-overlap stories, 4,000 swappable stories
in at least 1,000 groups and 16,000 exchanged targets absent
from both sources. These floors use counts checked before fitting.
Reconstruct at least 99% of the actual source messages exactly
per tree, as in F388. On 512 pilot stories require Full to save
.02 bits per ID over a half-panel exchange. Match raw F258
logits, isolate the first forecast from edited later targets,
check donor direction, constant controls, the frozen models and
one disposable update per adapter. Check cutoffs on synthetic
arrays. Requalify any model, panel or code change. Replay from
the saved checkpoints in a new process, compare arrays and
independently recount schedules, eligibility, costs, contrasts
and decisions on CPU.
