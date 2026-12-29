# F150 · Does a curriculum help a reader recover one remote digit?

**Complete · 29 December 2026** · Report `exp/00150` · Training source `8606f7b9` · [Plan](../tasks/00138-thin-cue.md) · [Implementation](../dev/thin_cue.py) · [Makefile](Makefile)

**Yes, on both starts.** Cross reads older history through four
pooled summaries. After practicing with 128 copies of an answer,
then 16 and finally one, it recovered **1,536/1,536 single digits**
on each start. Practicing on one digit throughout yielded
**951/1,536** and **1,328/1,536** in the same number of updates.
Erasing the summaries returned all four runs to chance (12.5%).

[Explore checkpoints and digit errors](/home/user/data/research/llm-fundamentals/exp_00150/001_thin_cue/comparison.html) · [Counts](/home/user/data/research/llm-fundamentals/exp_00150/001_thin_cue/scores.json) · [Decision](/home/user/data/research/llm-fundamentals/exp_00150/001_thin_cue/decision.json) · [Admission](/home/user/data/research/llm-fundamentals/exp_00150/001_thin_cue/setup.json)

## When the reader learned to recover a single digit

Every check used the same fresh probe of single digits in 2,048
bytes of uppercase filler ending in a question mark. The table
gives correct answers out of 1,536. Direct practiced on one digit
throughout. Thin got 128 copies per input for the first 480 updates
and 16 copies for the next 480. From update 961 the schedules
received identical inputs and labels.

| Cross practice | Start | Initial | 480 | 960 | 1,440 | 1,920 | 2,400 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | 1471 | 192 | 189 | 192 | 190 | 322 | 951 |
| Thin | 1471 | 192 | 321 | 1,497 | 1,536 | 1,536 | 1,536 |
| Direct | 1472 | 192 | 450 | 939 | 1,140 | 1,245 | 1,328 |
| Thin | 1472 | 192 | 192 | 1,521 | 1,536 | 1,536 | 1,536 |

**Before the first singleton training update**, Thin already
recovered 97.5% and 99.0% on the singleton probe. Its weakest
distance at this point scored 488/512 (95.3%). The first chunk
of 128 copies alone gave only 20.9% and 12.5%. The test leaves
open whether another chunk of 128 copies would also have worked.

Direct was still improving at the end. Errors clustered by digit.
At 1471 it missed all 192 cases each of 0, 6 and 7. At 1472 it
recovered 0 just once. Thin's final leads of **38.1 and 13.5
percentage points** cleared the registered ten-point margin
separately on each start.

## What exact attention and erasure show

The digit fell in one of three 128-byte blocks counting from one.
Each distance has 64 held fillers with all eight answers 0–7 on
each. These are paired outcomes. Each cell gives final hits out
of 512. A pass requires 461 or more at every distance. The last
column gives the first sampled pass followed only by passes.

| Practice | Reader | Start | Block 1 | Block 5 | Block 9 | Sustained from |
|---|---|---:|---:|---:|---:|---:|
| Direct | Dense | 1471 | 507 | 511 | 512 | 960 |
| Direct | Dense | 1472 | 512 | 512 | 512 | 1,440 |
| Thin | Dense | 1471 | 512 | 512 | 512 | 480 |
| Thin | Dense | 1472 | 512 | 512 | 512 | 960 |
| Direct | Exact | both | 512 | 512 | 512 | 480 |
| Thin | Exact | both | 512 | 512 | 512 | 960 |
| Direct | Cross | 1471 | 313 | 320 | 318 | — |
| Direct | Cross | 1472 | 432 | 448 | 448 | — |
| Thin | Cross | both | 512 | 512 | 512 | 960 |
| Both | Local and erased Cross | both | 64 | 64 | 64 | — |

Dense uses full projections and full attention. Exact keeps full
attention with the channel groups and starting weights of Cross.
Both passed the final check on each start and schedule, qualifying
all four comparisons. Under Direct, Exact beat Cross by at least
ten points at all three distances on both starts. Thin closed this
gap. The same architecture can use a single remote byte once it
learns how. A deficit at this budget does not establish that pooling
necessarily destroys the information.

Cross keeps the previous block and the causal part of the current
block alongside four pooled ranges of older keys and values.
Local zeros the remote slots throughout training. Erased Cross
zeros them only at the final check. Both gave identical logits
for all eight alternatives within every set. Exact itself reached
the floor sooner with Direct. The curriculum benefit is specific
to the reader and the budget.

## What carried over from F147

[F147](../00147-typed-cue/README.md) stopped when Dense 1471
scored 768/1,536 after 480 updates. Here both schedules trained
from scratch for five times as long. Direct's initial weights
and first 480 batches matched F147 by hash. The training losses
[diverged](/home/user/data/research/llm-fundamentals/exp_00150/replay.log)
by the first logged batch at step 40. At step 480 they were
1.0063 nats in F147 and 0.4193 here. This run scored 1,135/1,536
on the new probe then passed by update 960. The cause of the
numerical difference is unresolved. We cannot say how continuing
the original failed checkpoint would have turned out.

Each update shuffled eight alternatives sharing one new filler.
A randomly positioned run of answer bytes replaced filler within
the designated block. Only the eight digit logits at the final
question mark counted. Across schedules we matched the underlying
filler, block, position draw and answer order. Each fit received
19,200 query labels and 39,321,600 input bytes. Thin got **29.4
times as many answer bytes** (564,480 versus 19,200). This leaves
the effects of repetition count and order entangled. Only two starts
and a unique digit in synthetic filler were tested. Selecting among
competing digits and retrieving names in prose remain separate tasks.

## Costs and safeguards

Use [F143](../00143-crossed/README.md)'s four-layer width-256 readers
with fixed sinusoidal positions and tied embeddings. Use cross-entropy
before each update, FP32 weights, BF16 Flash attention and fused AdamW
at 0.001, betas 0.9 and 0.95, decay 0.05 and gradient clipping at 1.
Keep optimizer state across chunks. Score probe 150999 at initialization
and every 480 updates without training on it.

The forward counts are per input across four layers. A MAC is one
multiply and accumulate. Projection counts include feedforward layers.
Add 65,536 MACs for the final readout. Time is the median of four
main fits per reader including synchronization, excluding transfers
and probes. The host was shared, so no speed conclusion follows.

| Reader | Parameters | Projection MACs | Attention MACs | ms per update |
|---|---:|---:|---:|---:|
| Dense | 3,215,872 | 6,442,450,944 | 4,297,064,448 | 16.65 |
| Exact | 1,643,008 | 3,221,225,472 | 4,297,064,448 | 18.34 |
| Local | 1,643,008 | 3,221,225,472 | 824,180,736 | 17.61 |
| Cross | 1,643,008 | 3,221,225,472 | 824,180,736 | 19.69 |

The attention counts include four remote slots on Local and Cross.
Pooling adds work to Cross. It reduces 4,194,304 scalars to 32,768
block means and uses cumulative sums to form 131,072 summary scalars.
Across 18 fits including pilots, training took 43,200 updates.
The 112 probe checks used 21,504 forward calls for 172,032 answers
before verification.

All 21 admission checks passed. Separate Dense pilots at 1470 on
probe 150900 were perfect from 480 onward. The oracle recovered
every digit and scored zero after rotating the cue. The common
suffix gave exactly 12.5%. All 8,544 training and probe suffixes
were distinct between sets, including earlier probes. Edits to
future bytes changed no earlier logits on the RTX 3090. Reference
projection and attention errors stayed below 9 × 10⁻¹⁶ including
gradients.

## Reproduction and next test

Use PyTorch 2.10.0+cu128, NumPy 2.4.2 and PCI-order device 0 in the
LLM environment. Inspect the setup before admitting a new run.

```sh
cd llm-fundamentals/00150-thin-cue
out=$(mktemp -d)/001_thin_cue
make preflight OUT="$out"
# After admission
make run verify page OUT="$out"
```

The [audit](../dev/thin_cue_verify.py) rebuilt the inputs and
reproduced every decision from initialization and 90 checkpoints.
It is a self-review with separate data and scoring code sharing
the F143 inference implementation. Both topic suites and 11 Python
tests passed. The first browser test selected block 1 by its label
when it meant block 5 by index. Selecting by value fixed the test.
All 432 displayed scores and 864 aggregate per-digit counts then
matched the audited results. The closed exam stayed sealed.

[Pilot log](/home/user/data/research/llm-fundamentals/exp_00150/pilot.log) · [Training and audit](/home/user/data/research/llm-fundamentals/exp_00150/main.log) · [Per-digit results](/home/user/data/research/llm-fundamentals/exp_00150/summary.log) · [Browser checks](/home/user/data/research/llm-fundamentals/exp_00150/browser.log) · [Archive checksums](/home/user/data/research/llm-fundamentals/exp_00150/results.sha256)

**Proposed next test.** Reverse the first two chunks to 16 then
128 copies while keeping the common 1,440 singleton updates. Match
the total exposure and test singletons at the same boundaries to
measure how much the order matters.
