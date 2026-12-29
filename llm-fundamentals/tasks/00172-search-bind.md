# F184 · Does a reader actually need the distant record?

**29 December 2026** · [F150](../00150-thin-cue/README.md) · [F183](../00183-attention-allocate/README.md)

## Why a prerequisite

F182 and F183 measured head fidelity. A retrieval experiment needs
a model that can answer the question in the first place. Establish
that before trying sparse substitutions. Use the existing F157
Dense readers, F151 normalization, architecture and tokenizer
unchanged. Adapt disposable copies to synthetic prompts. This
does not test general language retention. No closed exam.

## Task

Among 2048 input bytes of random lowercase filler put @A5 and @B2
with distinct independently sampled labels from digits 0–7. End
with @A or @B and predict the digit as the next byte over the full
256-byte vocabulary. Either key may appear first. Each record fits
in one 32-byte leaf with random offset. Use two different distance
bands among leaves 2–9, 10–17 and 18–25, indexed from zero. This
keeps all records outside the reach of four layers using just a
128-byte current and preceding block.

Use 96 fresh report groups per start, matched across starts. In
each group keep filler and positions identical. Ask both questions,
swap the two values and ask both again. Balance band pairs, order
and leaf occupancy. The four examples require association. An
answer that ignores either the question or the remote text misses
at least half and cannot pass a whole group. Include a second
probe for validation only and a separate training seed. Check no
group has a shared filler suffix across splits. Use a literal parser,
an erased control and a restriction to local attention.

## Training and gate

One RTX 4090, BF16 autocast with FP32 weights. Start with F157 1461,
then 1462. Train final-byte cross entropy on 8 independent examples
per update. Present 8 copies of each record within its leaf for
480 updates, 2 for 480 more, then singletons until update 2400.
Use random offsets among all starts that fit. Same synthetic
stream for both fits. AdamW at 0.0003 with 80-step warmup, betas
0.9 and 0.95, decay 0.05 and global clipping at 1. Measure validation
singletons before training and every 480 updates. Evaluate report
singletons in FP32 at the fixed end. Archive both trained weights.

Before training, verify each input identity and parse labels. Check
control coverage, non-leakage and graph/eager equivalence of three
changed updates per start including a zero-rate update. Verify
native competency on F157 validation row 0. Stop on failed admission,
nonfinite results or 15 minutes compute.

Each start must reach at least 90% report accuracy in **each**
distance band and 75% complete four-way groups, with zero complete
groups on either erasure or local attention. Report paired group
counts, target and decoy rates and accuracy by band. Allow only
qualifying starts into sparse tests. A split result is inconclusive.
If both fail, diagnose the training signal before changing search.
