# F166 · Crossing helps more than keeping the same pairs

**Negative on the Dense quality target · 29 December 2026** · Source `exp/00166` · Trainer `41e8621e` · [Plan](../tasks/00154-channel-stories.md) · [Interactive curves and 64 continuations](/home/user/data/research/llm-fundamentals/exp_00166/001_stories/comparison.html) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00166/001_stories/verified.json)

**Partner changes paid for themselves in prediction quality.** Cycle
and Fixed had identical weights at initialization. Just changing who
could mix after each projection improved both starts at both widths.
Yet even the better grouped reader missed the preset Dense tolerance
of 0.05 bits per byte. At 2,048, Cycle first crossed 1.2 validation bits per byte
in 95–96 seconds and Dense in 223 seconds. Dense eventually
finished 0.140–0.143 bits per byte ahead. At 1,024, Butterfly
and Cycle traded places between starts.

## Same width, context, targets and updates

All 16 models use full causal attention to the previous bytes plus the
current byte, predicting one byte ahead. Keep four layers, head size 64,
normalized Q/K, fourfold GeLU expansion, tied byte readout and sinusoidal
positions. Keep four 512-byte sequences per step. Each fit saw 40,960,000
target bytes without replacement in 20,000 updates. The starts use
different rows and initializations. Within each start inputs, order,
schedule, embedding initialization and GPU are matched across arms
at a given width. Cycle and Fixed also match on every parameter.
The rows represent different parameter budgets. See the
[similar-size control](../00167-channel-budget/README.md) for that
separate question.

Each pair below is seed 1461 / 1462. The table reports open held-out
bits per byte (lower is better), top-1 accuracy in percent and elapsed
training seconds. Compare time within width. **1,024 ran on the 3090,
2,048 on the 4090.** [F165](../00165-channel-cost/README.md) measures
all widths on one device.

| Width | Reader | Parameters | Bits/byte | Accuracy % | Seconds |
|---:|---|---:|---:|---:|---:|
| 1024 | Dense | 50,612,224 | 0.80840 / 0.80736 | 82.10 / 82.12 | 449.3 / 449.5 |
| 1024 | Butterfly | 12,863,488 | 0.91245 / 0.91288 | 79.93 / 79.96 | 352.2 / 352.3 |
| 1024 | Cycle | 6,572,032 | 0.92270 / 0.89899 | 79.74 / 80.27 | 230.9 / 233.4 |
| 1024 | Fixed | 6,572,032 | 1.06235 / 1.04254 | 76.88 / 77.28 | 219.8 / 219.8 |
| 2048 | Dense | 201,887,744 | 0.77571 / 0.77880 | 82.73 / 82.66 | 742.8 / 744.0 |
| 2048 | Butterfly | 29,921,280 | 0.85759 / 0.86767 | 81.00 / 80.83 | 310.6 / 311.0 |
| 2048 | Cycle | 13,144,064 | 0.91881 / 0.91857 | 79.82 / 79.77 | 190.6 / 191.2 |
| 2048 | Fixed | 13,144,064 | 1.00506 / 0.97955 | 78.06 / 78.54 | 181.0 / 181.6 |

Dense mixes all channels. Butterfly crosses every bit of the
64-channel bundle index within each map. Cycle changes just one
bit per map, spreading information over successive maps. Fixed
repeats the first bit. The last two still share normalization
statistics and the byte vocabulary. The full attention operation
remains quadratic in sequence length for every model.

## Decisions

Loss differences subtract the second reader from the first. A negative
difference favors the first. Speed divides the second reader's seconds
by the first reader's seconds. A value above one means faster training
for the first reader. Require no more than 0.05 bits per byte above
Dense, or at least 0.01 below Fixed for the separate wiring question.

| Width | Pair | Difference in bits/byte | Speed ratio | Decision |
|---:|---|---:|---:|---|
| 1024 | Cycle vs Dense | +0.11430 / +0.09162 | 1.946 / 1.926 | fail |
| 1024 | Butterfly vs Dense | +0.10405 / +0.10552 | 1.276 / 1.276 | fail |
| 1024 | Fixed vs Dense | +0.25395 / +0.23518 | 2.044 / 2.045 | fail |
| 1024 | Cycle vs Fixed | -0.13965 / -0.14356 | 0.952 / 0.942 | pass |
| 2048 | Cycle vs Dense | +0.14310 / +0.13977 | 3.896 / 3.891 | fail |
| 2048 | Butterfly vs Dense | +0.08188 / +0.08887 | 2.391 / 2.392 | fail |
| 2048 | Fixed vs Dense | +0.22935 / +0.20075 | 4.104 / 4.097 | fail |
| 2048 | Cycle vs Fixed | -0.08625 / -0.06098 | 0.949 / 0.950 | pass |

## How fast did the learning happen?

Entries show the first observed validation crossing, in steps and
seconds. The validation points are discrete. The record only bounds
when learning passed each threshold. All alternatives had already
finished their 20k updates by the time same-width Dense finished.
Their last available points at that time are their 20k points.
No additional training time was extrapolated.

| Width | Reader | 1.5 bits/byte | 1.2 bits/byte |
|---:|---|---:|---:|
| 1024 | Dense | 4k · 89.9 / 4k · 89.9 | 6k · 134.8 / 6k · 134.8 |
| 1024 | Butterfly | 6k · 105.6 / 6k · 105.7 | 10k · 176.1 / 10k · 176.1 |
| 1024 | Cycle | 6k · 68.6 / 6k · 69.9 | 10k · 114.8 / 10k · 116.6 |
| 1024 | Fixed | 6k · 65.9 / 6k · 65.9 | 16k · 175.8 / 16k · 175.8 |
| 2048 | Dense | 4k · 148.6 / 4k · 148.7 | 6k · 222.9 / 6k · 223.1 |
| 2048 | Butterfly | 6k · 93.2 / 6k · 93.3 | 8k · 124.2 / 10k · 155.5 |
| 2048 | Cycle | 6k · 57.1 / 6k · 57.3 | 10k · 95.3 / 10k · 95.6 |
| 2048 | Fixed | 6k · 54.3 / 6k · 54.5 | 14k · 126.7 / 14k · 127.1 |

On the first 4090 start, after 4,000 steps Dense had validation
loss 1.201 to Cycle's 1.594. But Cycle reached 1.090 at 14,000
steps in 133 seconds, before Dense finished those first 4,000 in
149 seconds. At 20k the order reversed again in favor of Dense.
Running the cheap model longer is a different experiment.

## Checks and limitations

Training used the [F165 model](../dev/channel_model.py) and CUDA graph,
BF16 Flash attention, FP32 weights and loss, gradient clipping and fused
AdamW. Ramp to 0.0003 over 1,000 steps, hold through 14k, then cosine
to 0.00003. Reverse the four-reader order on start two. Time the whole
training loop with synchronization at evaluation boundaries, excluding
setup, validation and disk. The two GPUs ran concurrently.

All gates passed on real inputs. The eight pilots each reduced loss
by more than one bit on a repeated batch. Future edits had zero effect
on earlier predictions. Training examples and rates changed during
graph replay and the fourth pilot update had zero weight movement as
intended. The independent verifier rebuilt the F146 corpus, checked
exact row overlap across training and held-out streams, regenerated the
draws, seeds and rate vectors and checked all update traces. Reloaded
models agreed with independent FP64 short-prefix logits to 5.7e-14 or
better. On the first 131,072 validation and 1,048,576 report targets,
FP64 log scoring reproduced final losses within 4.2e-08 bits per byte
including position means, with identical top-1 counts. Only final
weights survive. Intermediate points come from training records.

Inspect all four prompts per model, generated with temperature 0.8
and shared random draws across readers. All 192 new bytes per prompt
were replayed against the completed prefix. On prompt one, start 1461 at width 2,048, Dense kept
Mia talking to the frog while Cycle moved to an unrelated town.
At width 1,024 even Dense introduced a boy and a bird. These
examples are illustrative. Accuracy on the next byte
cannot establish story coherence. [F168](../00168-channel-names/README.md)
asks whether the model changes a later choice after an earlier name
changes. These are two starts, one learning-rate schedule and open
TinyStories splits. Width changes the number of heads. The fixed
training budget favors models that learn from fewer examples.

## Reproduce

Use the topic environment, local TinyStories shards, fresh output
directory and [F165](../00165-channel-cost/README.md) artifacts.
The Makefile selects GPU 0 for 1,024 and GPU 1 for 2,048. Use the
original card for every stage within width. Run both widths in
parallel for the main fits. Check [admission](../tasks/00154-channel-stories.json)
after the combined setup.

```sh
make test corpus
make preflight WIDTH=1024
make preflight WIDTH=2048
make admit
make run WIDTH=1024 & first=$!
make run WIDTH=2048
wait "$first"
for width in 1024 2048
do
  make verify samples WIDTH="$width"
done
make report page
```

See the [driver](../dev/channel_stories.py), [verification](../dev/check_channel_stories.py),
[sampler](../dev/channel_samples.py) and [viewer](../dev/show_channel_stories.py).
