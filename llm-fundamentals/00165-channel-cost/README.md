# F165 · Crossing channels pays off at larger widths

**Complete · 29 December 2026** · Source `exp/00165` · Training and checks `cced94c0` · [Plan](../tasks/00153-channel-cost.md) · [Interactive wiring and timing](/home/user/data/research/llm-fundamentals/exp_00165/001_cost/comparison.html) · [Verified data](/home/user/data/research/llm-fundamentals/exp_00165/001_cost/verified.json)

**Both ways of changing partners beat the 1.25× speed requirement at
width 2,048 in all four rounds.** With full causal attention, Butterfly
trained 2.39× as many byte positions per second as Dense. Cycle reached
3.89×. Fixed was fastest at 4.09×. This matters for interpretation.
Simply using narrow groups saved time. Changing partners cost a little
extra. [F166](../00166-channel-stories/README.md) tests whether the
exchange helps predict text.

## Same context and training step

Median milliseconds per update on one RTX 4090. The last three columns
divide Dense time by the indicated alternative's time.

| Width | Dense | Butterfly | Cycle | Fixed | Butterfly speed | Cycle speed | Fixed speed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 1.758 | 2.573 | 1.833 | 1.779 | 0.68× | 0.96× | 0.99× |
| 512 | 3.383 | 4.065 | 2.526 | 2.386 | 0.83× | 1.34× | 1.42× |
| 1024 | 10.180 | 7.457 | 4.506 | 4.262 | 1.37× | 2.26× | 2.39× |
| 2048 | 37.112 | 15.506 | 9.549 | 9.072 | 2.39× | 3.89× | 4.09× |

At 2,048, the paired speed ratios were 2.392, 2.395, 2.391 and
2.394 for Butterfly and 3.881, 3.886, 3.891 and 3.891 for Cycle.
At 256 all three packed variants lost on the aggregate median.
At 512 only Cycle and Fixed saved time. For the deeper Butterfly
product the crossover here was between 512 and 1,024.

Every row used four layers, 4 × 512 random input bytes, full causal
Flash attention, head size 64, F151 normalized Q/K, fourfold GeLU
expansion, shared byte embedding and readout, BF16 products and FP32
weights and loss. Each step includes copies of changing GPU-resident
bytes and learning rate, logits, backward, clipping and fused AdamW.
Four rotations used paired seeds, fresh moments and identical bytes
and embeddings within each width. Use the median of 20 synchronized
16-update batches after eight warmups per round. Paired ratios use
the medians within each round. Startup and evaluation are separate.

## What becomes cheaper

Number the 64-channel bundles. A packed stage joins pairs whose
indices differ by one selected bit. It applies a separate matrix
to each pair and restores the original order. With four bundles
the two stages connect AB/CD and then AC/BD. This is the channel
idea behind [F143](../00143-crossed/README.md), generalized to many
groups. We changed the pairing inside the maps and kept the full
attention path used by [F156](../00156-story-normalized/README.md)
Dense. These new models differ from that study's two-group Exact.

* **Butterfly** visits every bit within each of QKV, attention
  output, expansion and contraction. At width D with S = log₂(D/64)
  that costs 128D × [12 + 4(S−1)] weights per layer versus 12D²
  in Dense. Each map has structural access to all input bundles.
  The factorization restricts which matrices can be represented.
* **Cycle** spends one stage per map, rotating bits across consecutive
  maps. Every S consecutive stages spread direct information across
  all bundles in these widths. **Fixed** repeats bit zero. Its
  direct paths reach two bundles. It shares normalization statistics
  and the tied embedding and readout, so information is still shared.
  Cycle and Fixed each spend 12 × 128D weights per layer.
* Thus at fixed sequence length T, Butterfly costs O(D log D)
  for channel maps and Cycle costs O(D) at fixed depth. Maintaining
  Cycle's full structural reach as D grows without bound needs at
  least S maps. At four layers there are only 16 maps. The vocabulary
  is fixed at 256. **Every reader retains O(T²D) full attention.**
  The study makes no claim of subquadratic context cost.

| Width | Reader | Parameters | Forward GMAC / batch | Capture ms | Peak MiB | Targets/s |
|---:|---|---:|---:|---:|---:|---:|
| 256 | Dense | 3,215,872 | 7.65 | 55.9 | 714 | 1,164,670 |
| 256 | Butterfly | 2,167,296 | 5.51 | 83.4 | 711 | 796,091 |
| 256 | Cycle | 1,643,008 | 4.43 | 61.1 | 690 | 1,117,457 |
| 256 | Fixed | 1,643,008 | 4.43 | 59.3 | 688 | 1,151,511 |
| 512 | Dense | 12,723,200 | 28.19 | 53.1 | 1016 | 605,326 |
| 512 | Butterfly | 5,383,168 | 13.16 | 112.1 | 933 | 503,818 |
| 512 | Cycle | 3,286,016 | 8.86 | 66.6 | 845 | 810,839 |
| 512 | Fixed | 3,286,016 | 8.86 | 64.8 | 841 | 858,518 |
| 1024 | Dense | 50,612,224 | 107.92 | 66.1 | 1931 | 201,173 |
| 1024 | Butterfly | 12,863,488 | 30.61 | 143.8 | 1446 | 274,650 |
| 1024 | Cycle | 6,572,032 | 17.73 | 76.1 | 1174 | 454,544 |
| 1024 | Fixed | 6,572,032 | 17.73 | 74.2 | 1164 | 480,471 |
| 2048 | Dense | 201,887,744 | 422.00 | 167.9 | 5104 | 55,184 |
| 2048 | Butterfly | 29,921,280 | 69.81 | 206.4 | 2569 | 132,078 |
| 2048 | Cycle | 13,144,064 | 35.45 | 88.8 | 1820 | 214,466 |
| 2048 | Fixed | 13,144,064 | 35.45 | 86.1 | 1801 | 225,740 |

Forward counts include both causal attention products and the
readout, excluding elementwise work and data rearrangement. Startup
includes graph construction and warmup. Peak allocated memory includes
the higher of capture and update peaks and one full positional table.
Timing includes the actual cost of rearranging features. At 2,048
Cycling cut the logical forward count by about 11.9×, far more than
the measured speed gain.

## Checks and limits

The first attempt at a wider diagnostic stopped on an inherited
four-head reshape. The diagnostic now checks groups of four heads
and computes the full bound. We reran all gates after making the
position cache specific to each timing job. Every model agreed with
independent per-pair products and explicit softmax within 2.06 × 10⁻¹⁴
on CPU FP64 prefixes. Tests covered gradients and corrupted pairing,
normalization and input order. Changing byte zero affected predictions
at positions 384 and 511. All 48 suffix edits left prefix logits
unchanged. All 128 qualification updates passed, including the zero
rate. Worst eager versus graph disagreements were 0.000855 nats and
0.58 of eager displacement. The timing verifier regenerated 64
starts, byte streams, rates, counts and ratios and checked 5,632 finite
loss and norm pairs. Both topic test suites passed.

Random bytes make this a step-cost test. These measurements cover
one GPU, one batch shape, tied byte vocabulary and a fixed training
implementation. They cannot settle learning speed, generation cost
or quality. At width 2,048 Cycle has 13.14M parameters and Dense
has 201.89M. A smaller dense model is an important additional control.

## Reproduce

From this directory with the topic virtual environment and an empty
output directory, run the following on a 4090. The initial setup and
timing records share a twelve-minute limit. Inspect the setup against
[the admission rules](../tasks/00153-channel-cost.json) before timing.

```sh
export CUDA_VISIBLE_DEVICES=1
out="$(mktemp -d)/001_cost"
make test
make preflight OUT="$out"
make run OUT="$out"
make verify OUT="$out"
make page OUT="$out"
```

See the [model](../dev/channel_model.py), [direct computation](../dev/channel_reference.py),
[timing driver](../dev/channel_cost.py) and [record verifier](../dev/check_channel_cost.py).
