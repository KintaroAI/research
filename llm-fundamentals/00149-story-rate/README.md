# F149 · Fivefold smaller updates delayed the failure

**Negative · 29 December 2026** · [Registered comparison](../tasks/00137-story-rate.md) · [Learning curves and completions](/home/user/data/research/llm-fundamentals/exp_00149/001_stories/comparison.html)

**A good 20k full Transformer failed by 70k.** At the lower
0.0003 peak, Dense kept improving through 50k. Cross lost much of
its initial learning between 10k and 20k. Both triggered the
registered collapse rule on the first start. We completed that
pair, then stopped before the second start and the eight optional
fits. The failed reference prevents judging competitive quality.

## Where both readers lost ground

All numbers in this table are validation bits per byte, lower is
better. Each cell uses the same 524,288 bytes from the open data00
stream, scored independently from training. The other split for
reporting and clock comparisons contains 8,388,608 targets.

| Start 1461 | 6k | 10k | 20k | 30k | 40k | 50k | 60k | 70k | 80k | 90k | 100k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 1.059 | 0.948 | 0.844 | 0.799 | 0.770 | 0.754 | 0.828 | 3.740 | 3.890 | 4.001 | 4.003 |
| Cross | 1.228 | 1.108 | 3.182 | 2.609 | 2.284 | 3.164 | 2.999 | 3.119 | 3.422 | 3.370 | 3.290 |

Dense reached 1.5 by the 3k check and Cross by 6k. At 20k Dense
was still close to the two short [F148](../00148-rate-check/README.md)
controls. The first 0.50 regression after learning was at 70k for
Dense and 20k for Cross. Neither had to stop at 10k because both
still beat the 3.29849 bigram score then. The constant rate
plateau extends to 70k before cosine decay.

## Matched results on separate stories

| Budget | Reader | Updates | Seconds | Loss | Block start | Top byte | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 360 seconds | Dense | 46,100 | 360.30 | 0.75874 | 0.80399 | 83.22% | — |
| 360 seconds | Cross | 39,900 | 360.11 | 2.34075 | 2.43875 | 50.91% | — |
| Same data | Dense | 100,000 | 781.77 | 4.00028 | 4.01557 | 24.79% | 2,339 |
| Same data | Cross | 100,000 | 902.71 | 3.29083 | 3.29929 | 32.22% | 2,467 |

* At six minutes, Cross minus Dense +1.58201 [1.57783, 1.58635].
* At 100k, Cross minus Dense -0.70945 [-0.71094, -0.70799].

The 360-second measurements came before annealing. Intervals in
bits per byte resample the same 128 consecutive 65,536-byte blocks
of held text 2,000 times with seed 146. They apply to fixed weights.
This single pair supplies no estimate of variation between starts.
The timing includes device gathers, model and optimizer work and
synchronization every 100 steps. It excludes checkpointing, evaluation,
graph setup and idle time. Memory includes the resident training data.

## Diagnosis

The outcome flipped. At six minutes Dense still read the stories
well, while Cross had already deteriorated. By the end Cross beat
a failed Dense reference and was barely better than a bigram. Removing
Cross summaries changed its loss by −0.00017 bits/byte. That says
little about their value in a healthy reader. Cross took 15.5% longer.
Peak memory is the maximum over the full run. Block start covers
the first 16 positions in each 128-byte block.

**Looking only at the first layer missed the Cross failure.** As in
[F146](../00146-story-depth/stability.md), sample the last query
of each block, four heads, eight fixed validation rows. Count how many
assign over 99.9% of their weight to a single position. All seven
Cross first-layer snapshots scored zero out of 512. A post hoc
[extension to all four layers](../dev/story_layers.py) found the
other layers behaving differently.

| Reader | Steps | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
|---|---:|---:|---:|---:|---:|
| Cross | 6,700 | 0 | 0 | 0 | 0 |
| Cross | 13,300 | 0 | 135 | 0 | 0 |
| Cross | 20,000 | 0 | 256 | 1 | 0 |
| Cross | 39,900 | 0 | 247 | 247 | 4 |
| Cross | 100,000 | 0 | 124 | 323 | 0 |
| Dense | 46,100 | 0 | 0 | 0 | 0 |
| Dense | 100,000 | 512 | 205 | 204 | 0 |

At 20k two of the four second-layer Cross heads put almost all their
weight on one position in all 128 sampled distributions per head.
This is a diagnostic association. It does not identify what set off
the instability. The extended check reused the exact first-layer
counts, and explicit CPU attention in FP64 agreed with the reader
within 1.2 × 10⁻¹⁰ in attended values across all layers and snapshots.
[All per-head counts and entropies](/home/user/data/research/llm-fundamentals/exp_00149/001_stories/layers.json).

The [paired sample reader](/home/user/data/research/llm-fundamentals/exp_00149/001_stories/comparison.html)
includes all 16 continuations. On “Once upon a time, a little” Dense
continued “awa ft me v” and Cross “wa hid imu wasthe kis wounge”.
Across prompts we saw fragments of words and names without a coherent
plot. Five continuations stopped at a double newline and eleven reached
720 bytes. We reused the prompts, temperature 0.8 and seeded draws
from F146. Every sampled byte matched the parallel FP64 check.
The maximum logit discrepancy was below 1.2 × 10⁻⁹.

## Reproduce

The only training change from [F146](../00146-story-depth/README.md)
was the schedule amplitude. Both readers use 8 × 2,048-byte inputs,
1,638,400,000 targets per fit, seed 1461, four layers of width 256,
one tied byte table, graph replay, BF16 Flash attention and FP32
parameters. Initialize both from scratch. Linear warmup for 1,000
steps reaches 0.0003, hold through 70k, then decay to 0.00003. The
composition of the training, validation and report streams, coverage,
normalization, row order and exclusions are those of F146.

All 12 admission checks passed on the 4090. The streams and order
matched F146, all 100,000 rates agreed with the independent calculation
and both short lower-rate F148 controls qualified. The largest
eight-step difference from eager updates was 0.0594% of parameter
movement. The independent verifier rebuilt the streams, reloaded the
two final and two clock checkpoints, checked causality, rescored both
splits and checked erasure. The source identities and open scores are in
[the archive](/home/user/data/research/llm-fundamentals/exp_00149/).
No closed test was opened.

From this directory with local TinyStories JSON, the archived F146
and F148 artifacts and the topic PyTorch environment, use new scratch
paths. Check setup before training. Training the first pair alone
reproduces the declared stop without requesting a disallowed fit.

```sh
export OUT=/tmp/new-f149/001_stories CACHE=/tmp/new-f149/streams
export CUDA_VISIBLE_DEVICES=1
make -C ../dev test_all
make preflight
make run FITS="Dense-1461 Cross-1461"
make verify attention layers sample page
make -C ../dev test_all
```

## Decision

Keep this result alongside F146. The same rate can look promising
at 20k and lose almost everything later. [F154](../00154-story-small-rate/README.md)
lowers the peak to 0.00012. [F151](../00151-qk-scale/README.md)
tests a distinct mechanism, bounding attention scores by scaling
queries and keys. Recheck through 100k before rating either remedy.
