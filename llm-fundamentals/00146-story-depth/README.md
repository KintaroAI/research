# F146 · Both TinyStories readers lost their early gains

**Negative · 29 December 2026** · [Registered comparison](../tasks/00134-story-depth.md) · [Learning curves and all 32 completions](/home/user/data/research/llm-fundamentals/exp_00146/001_stories/comparison.html)

**At a peak learning rate of 0.0015, neither model sustained useful
story generation.** Cross missed the 0.05 bits/byte margin on both
starts at 100,000 updates. The full Transformer also deteriorated so
much that this run cannot establish the cost of compressing attention.
In [F148](../00148-rate-check/README.md), a fivefold lower peak rate
kept Dense healthy for 20k updates in two execution modes. Give the
longer comparison and its optional controls to that schedule in
[F149](../00149-story-rate/README.md).

## What happened

The 4090 saw identical data and order within each start. Every fit
consumed 1,638,400,000 UTF-8 target bytes, with 8 sequences of 2,048
per update. The readers have four layers of width 256. Dense
(3,215,872 parameters) uses full causal attention. Cross (1,643,008)
combines alternating groups in its linear layers with 128-byte detail
blocks and means of increasingly large older intervals. See
[F143](../00143-crossed/README.md) for wiring and complexity. Both
used the [F144](../00144-graph/README.md) graph and optimizer.
Validation loss fell below 1.5 bits per byte at the 3,000-update
check in all four runs, after 23.4 seconds for Dense and 27.1 for
Cross. At 10,000 all four still beat the bigram control of 3.29849.

| Reader | Start | Validation at 6k | At 10k | At 20k | At 100k | Report at 100k | Byte accuracy | Block start | Train seconds | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 1461 | 0.925 | 0.994 | 4.410 | 3.244 | 3.24239 | 33.81% | 3.28275 | 781.60 | 2,339 |
| Cross | 1461 | 1.177 | 3.218 | 3.112 | 3.435 | 3.43462 | 30.52% | 3.46433 | 908.06 | 2,467 |
| Dense | 1462 | 0.924 | 1.285 | 3.842 | 2.896 | 2.89646 | 39.09% | 2.91419 | 781.06 | 2,396 |
| Cross | 1462 | 1.191 | 2.681 | 1.518 | 3.514 | 3.51415 | 31.90% | 3.56510 | 903.84 | 2,483 |

Loss is bits per target byte, lower is better. Block start covers
the first 16 positions in each 128-byte block. Erasing remote means
from final Cross raised loss by 0.00116 and 0.05696. Peak allocation
includes the resident training stream. Synchronized training times
include device gathers and updates. Evaluation, checkpointing and
graph preparation are separate. Cross took 16.2% and 15.7% longer.

| Start | Budget | Dense steps | Cross steps | Dense loss | Cross loss | Cross minus Dense, paired 95% interval |
|---|---|---:|---:|---:|---:|---|
| 1461 | 360 s | 46,200 | 39,400 | 3.40644 | 3.57708 | +0.17064 [0.16970, 0.17149] |
| 1462 | 360 s | 46,100 | 39,900 | 3.13688 | 1.40076 | −1.73612 [−1.73901, −1.73318] |
| 1461 | Equal data | 100,000 | 100,000 | 3.24239 | 3.43462 | +0.19223 [0.18892, 0.19536] |
| 1462 | Equal data | 100,000 | 100,000 | 2.89646 | 3.51415 | +0.61769 [0.61547, 0.61990] |

The second Cross clock snapshot caught a temporary recovery. The
opposite signs across starts illustrate why measuring one checkpoint
can mislead. Intervals resample 32-row blocks of open report data
2,000 times, holding trained weights fixed. They miss training
variability. The split contains 8,388,608 targets from a stream of
10,831 held stories. Normalized exact duplicates across splits were
excluded. Similar plots can occur in several splits.

## Diagnosis

In a [post hoc check](stability.md), the number of 512 sampled
first-layer queries placing over 99.9% of their mass on one key
changed from 0 to 511 between the first two one-minute Dense snapshots
on 1461. On 1462 it went from 0 to 482. Final counts were 461 and
401 for Dense, 239 and 254 for Cross. This is an association with
the instability. [F151](../00151-qk-scale/README.md) tests the
effect of a direct intervention.

All 32 final continuations are available in prompt order. The first
prompt, “Once upon a time, a little”, continued with “dod dn obes
werthe” for Dense and “ tc av he s terred” for Cross on 1461. Some
words and names recur. None of these sets support coherent character
or event tracking. Six samples ended with a double newline and 26
reached 720 bytes. All sampled bytes matched a parallel FP64 rescore
at temperature 0.8 with the original draws. No retries or filtering.

## Checks and deviations

- All nine setup checks passed. The independent verifier rebuilt
  2,111,201 training stories from data02 onward, held streams and
  both draws. It reloaded all four fits at the final and clock
  comparisons, checked validation and erasure and compared the two
  implementations in FP64. Data00 supplied validation and data49
  supplied report text. No closed examination was used.
- The shell for Dense 1461 was terminated after 28k. The saved 25k
  model, optimizer moments and steps, deterministic draw and training
  clock were restored. Recomputed updates replace the lost segment.
  Wall time spent on discarded updates and recovery is excluded.
  Deterioration started before the interruption. The other three
  fits ran uninterrupted.
- The primary comparison ran to completion. We moved the optional
  Exact, Tree, Local and Small controls to F149 after seeing the
  deterioration, to test them against a usable full Transformer.
  This leaves their high-rate behavior unknown.

## Reproduce

Use the local TinyStories JSON installation described in
[the topic guide](../CLAUDE.md) and the PyTorch environment in
`dev/venv`. Select the 4090 by PCI index. Run from this directory
with new scratch paths. Review the setup evidence before training.

```sh
export CUDA_VISIBLE_DEVICES=1
export OUT=/tmp/new-f146/001_stories CACHE=/tmp/new-f146/streams
mkdir -p "$OUT" "$CACHE"
make -C ../dev test_all
make preflight
make run FITS="Dense-1461 Cross-1461 Cross-1462 Dense-1462"
make verify attention sample page
make -C ../dev test_all
```

[Archived checkpoints, source identities, checksums, scores and logs](/home/user/data/research/llm-fundamentals/exp_00146/).
The original JSON and rebuilt streams remain outside Git. Check the
open split and draw hashes before comparing another build.
