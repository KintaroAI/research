# F173 · Cycle and Butterfly catch Dense at the same training time

**Complete · 29 December 2026** · Source `exp/00173` · Trainer `410665a7` · [Plan](../tasks/00161-channel-clock.md) · [Curves and stories](/home/user/data/research/llm-fundamentals/exp_00173/001_clock/comparison.html) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00173/001_clock/verified.json)

**Changing the budget reversed the ranking on both starts.** At width 2,048
and 20,000 updates [F166](../00166-channel-stories/README.md) favored Dense,
then Butterfly, then Cycle. With the same training seconds on one RTX 4090,
Cycle had the lowest next-byte error and loss, followed by Butterfly and
Dense. Cycle made 6,508 and 6,305 fewer mistakes than Dense per 1,048,576
open report targets. It also saw 3.89 times as many training targets.

## What the same time bought

The two rows for Dense reuse the original training clocks and saved weights.
Each comparison uses the Dense budget for the same seed. The largest overrun
was 15.49 milliseconds. All four fresh fits finished within the planned 0.1%.

| Seed | Design | Training s | Updates | Target bytes | Bits/byte | Error | Loss minus Dense |
|---|---|---:|---:|---:|---:|---:|---:|
| 1461 | Butterfly | 742.7986 | 47,791 | 97,875,968 | 0.76789 | 17.075% | -0.00782 |
| 1461 | Cycle | 742.7896 | 77,790 | 159,313,920 | 0.74838 | 16.653% | -0.02733 |
| 1461 | Dense | 742.7832 | 20,000 | 40,960,000 | 0.77571 | 17.274% | +0.00000 |
| 1462 | Butterfly | 743.9631 | 47,896 | 98,091,008 | 0.77170 | 17.171% | -0.00710 |
| 1462 | Cycle | 743.9603 | 77,796 | 159,326,208 | 0.75394 | 16.742% | -0.02486 |
| 1462 | Dense | 743.9516 | 20,000 | 40,960,000 | 0.77880 | 17.343% | +0.00000 |

Both designs passed the F166 tolerance of at most 0.05 extra bits/byte on
both starts. Both also cleared the stricter test of lower loss on both
starts. The smaller Butterfly advantage was about 0.007–0.008 bits/byte.
With just two starts these are observed rankings. The scores use a shared
open split and the paired differences are correlated.

## Learning curves

Validation uses 131,072 different target bytes. Each dot is an observation.
The first observed validation error at or below 25% came at 114.5 / 114.7 s
for Cycle, 155.4 / 155.3 s for Butterfly and 222.9 / 223.1 s for Dense.
These times bound when a threshold was reached. The curves join observations
and the main decision uses the final open report scores above.

![Seed 1461 validation error and bits per byte by elapsed training time](images/training-1461.png)

![Seed 1462 validation error and bits per byte by elapsed training time](images/training-1462.png)

### What changed since F166

| Model | Weights | Mean F166 error at 20k | Mean equal-time error | Mean F166 loss | Mean equal-time loss |
|---|---:|---:|---:|---:|---:|
| Cycle | 13,144,064 | 20.21% | 16.70% | 0.91869 | 0.75116 |
| Butterfly | 29,921,280 | 19.08% | 17.12% | 0.86263 | 0.76979 |
| Dense | 201,887,744 | 17.31% | 17.31% | 0.77725 | 0.77725 |

The models retain four layers, 32 heads, full causal attention over 512
bytes, normalized Q/K and a tied byte readout. Cycle changes the pairing
of channel bundles after each projection. Butterfly visits all five
pairing bits inside each projection. Dense has unrestricted projections.
These runs test training efficiency at one width. All retain quadratic
attention cost in sequence length.

The old runs ended their cosine decay at 20k and saved no optimizer
moments. Start each grouped design again with the original seed,
a fresh AdamW optimizer and the same training permutation. Extend that
permutation without replacement. Each batch contains 4 × 512 targets.
Keep the 1,000-update ramp to 0.0003. Hold until 70% of the budget,
then decay to 0.00003. Estimate time within a block from training
seconds per step so far. Record every rate and duration. At 20k
the new Cycle run on 1461 still had 22.34% validation error compared
with 20.24% after the original decay. Extra data and the extended
schedule change together. No single cause for the gain is isolated.

The timer includes the synchronized GPU training loop with input and
learning-rate copies into the captured step, backward, clipping and fused
AdamW. It excludes data staging, creation and transfer of schedule blocks,
setup, evaluation and disk operations. Dense used a historical clock on
the same physical device. Observed grouped update rates were within 0.18%
of their F166 rates. Seed 1461 ran Cycle first and seed
1462 ran Butterfly first. No other model trained on that GPU concurrently.

## Checks and limitations

* [Setup](/home/user/data/research/llm-fundamentals/exp_00173/001_clock/setup.json)
  passed on real training inputs. All 3.2M row shifts and exact overlap
  checks passed. The known, uniform and corrupted scoring cases had zero
  errors on 2,048 targets. All six causal suffix tests had zero effect.
  Both designs passed the eight-update eager versus graph check. Discarded
  16-update pilots improved by 2.10 and 3.17 bits/byte on a repeated batch.
* The first 80k row IDs (20k batches), initial weight hashes and validation
  losses at initialization matched F166 within each design and seed. First-step gradient
  norms differed slightly, so exact training trajectories did not replay.
  Training duration and intermediate validation values are recorded
  observations. The checker reconstructed every block, rate and draw,
  including the first applicable stopping condition. No fit stopped early.
* The separate [verifier](../dev/check_channel_clock.py) rebuilt the
  open F146 streams, checked the F166 reference artifacts, then reloaded
  **all six** models. Direct FP64 prefix logits agreed within 5.4e-14.
  FP64 log scoring on BF16 outputs reproduced the final validation and
  report losses including all 512 report position means within 4.8e-8
  bits/byte. Top-1 counts matched exactly.
* This is a reused open benchmark. The fixed 3.29849 bits/byte bigram
  stop threshold comes from the open report stream. Every 6k validation
  score was below 1.39. No held-out target entered a gradient update,
  and no checkpoint was selected on report loss. The closed exam stayed sealed.
* The [story browser](/home/user/data/research/llm-fundamentals/exp_00173/001_clock/comparison.html)
  pairs four prompts with the F166 sampling draws at temperature 0.8.
  All 4,608 generated bytes replayed exactly. On seed 1461 Cycle kept
  Mia, the frog and the hat in the first story. In the kite story it
  changed topic to a lonely cup. Butterfly's frog called itself a rabbit.
  Better next-byte scores alone do not establish better stories.

## Decision and next test

At width 2,048 with plentiful fresh bytes, use Cycle for this training
budget. For a fixed 20k sequence of batches, Dense still wins. [F167](../00167-channel-budget/README.md)
found that narrower Dense models learned faster for similar weight counts.
The missing control is **Dense 768 on the same 743-second budget**.
It has about as many parameters as Butterfly and took about 135 seconds
for 20k updates. Measure actual progress and raise the 100k safety cap
for that proposed test before launch. Keep the same data order and
check earlier-name use separately before changing the general default.

## Reproduce

The [clock and training driver](../dev/channel_clock.py) calls the
[F166 training tools](../dev/channel_stories.py) and [channel model](../dev/channel_model.py).
The [sampler](../dev/channel_clock_samples.py) reuses the exact F166 prompts
and draws. The [page builder](../dev/show_channel_clock.py) checks the
paired verdicts and sample identities. A clean export of the committed
code [reproduced the scores, samples and page byte for byte](/home/user/data/research/llm-fundamentals/exp_00173/recheck.log)
from saved checkpoints. Training itself was run once per design and seed.

Use the [topic environment](../CLAUDE.md), original F146 text shards and
the [F165](../00165-channel-cost/README.md) and F166 artifacts, including
the original 2,048-wide checkpoints, raw records and sampler. Use the
original 4090 with exclusive access. Set `OUT` to a fresh directory and
`CACHE`, `F165` and `F166` to local copies if available.

```sh
cd llm-fundamentals/00173-channel-clock
make test
make corpus
make preflight
make run
make verify
make samples
make page
make figures
```

For the archived run use `make verify samples page` on a copy of
[the outputs](/home/user/data/research/llm-fundamentals/exp_00173/001_clock/).
The optional figures target uses Node and Playwright Chromium. The timer
stops on the first synchronized block at or above the paired budget.
Actual step counts may change on a rerun.
