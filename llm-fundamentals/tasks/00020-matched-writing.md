# 00020 · Can the selector separate two kinds of stories?

**2026-12-27** · [F00033](../00033-matched-writing/README.md)

[F00029](../00029-byte-selector/README.md) showed that formatting alone gave away the
source frequently enough to make selection look easy. Strip all three sources to lowercase
letters and single spaces. Include a harder comparison within TinyStories, using its own
generator tags only for preparing the streams and controls.

## Sources, streams and safeguards

Use the original Tiny Shakespeare split and disjoint TinyStories shards 03 for training
and 00 for validation. Separate both story shards by recorded source, GPT-4 or GPT-3.5.
Use 786,433 bytes per training source, 65,537 per probe. Discard validation blocks
containing a contiguous 128-byte match to any training source, before any scoring.
Keep the same probes across models and report the exact exclusions. The probe streams
are separate from the F00025 text except that the Shakespeare source must reuse text
from its validation tenth. The formats, probes and paired contexts must be reproducible.

Build mixed streams for Shakespeare versus GPT-4 and GPT-4 versus GPT-3.5. Balance the
two sources exactly and try both initial orders. Use nominal 512-byte and 64-byte visits,
independent durations from 0.5 to 1.5 times the scale. Permit consecutive visits to the
same source, using independently shuffled 128-byte chunks for a splice control. Use
identical inputs for every predictor and no resets at switches. Report actual changes.

## Single comparison

Train the same dense 562,176-parameter F00022 network as three separate specialists plus
a joint model per pair. Use 2,048 updates per source, 2,048 targets per step,
seed 2701, AdamW 0.001. Joint models interleave paired updates, preserving the standalone
training order per source and consuming exactly the same examples as both specialists
combined. Give both versions the same probe and learning schedule per optimizer update.
Their total training compute is similar. A joint model uses half the parameters at inference.
Stop on nonfinite loss or above 4.5 BPB on the seen source at its 512th update.

Compare the shared network, equal probability mixture, causal two-state filter with
fixed transfer 1/256, its hard decision, pair-of-bytes proxy, and source-selected diagnostic.
The predictor sees no source labels. Assign all targets including the first ones after
each switch. Count selection accuracy and source score separately. Check the same-source
case. No tuning or supervised router.

## Decision

Pursue a separate branch for a pair if the causal mixture beats the shared model and
fixed halves each by at least 0.03 bits per byte (BPB) overall, with neither source worse
than the shared model by more than 0.03 on 512-byte visits, in both starting orders.
Also report if the separate models have no useful gain even with labels.
If short visits fail, do not claim success for arbitrary switching. One exploratory seed,
no claim that generator identities are distinct cognitive skills.
