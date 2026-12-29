# F147 · Can pooled attention recover a single distinct digit?

**Inconclusive · 29 December 2026** · Training source `exp/00147` (`3027a417`) · [Plan](../tasks/00135-typed-cue.md) · [Implementation](../dev/typed_cue.py) · [Makefile](Makefile)

**A single digit remains unresolved.** Dense learned it perfectly
in the pilot but reached only 50% on the first main start. That
stopped the one-byte comparison. At 16 copies, Cross recovered
**929/1,536** answers on one start and **1,536/1,536** on the other.
Exact attention with the same channel groups and starting weights
recovered every answer on both. The deficit did not repeat.

[Inspect the same eight choices across readers](/home/user/data/research/llm-fundamentals/exp_00147/001_typed_cue/comparison.html) · [Per-digit results](/home/user/data/research/llm-fundamentals/exp_00147/summary.log) · [Admission](/home/user/data/research/llm-fundamentals/exp_00147/001_typed_cue/setup.json) · [Checkpoint audit](/home/user/data/research/llm-fundamentals/exp_00147/verify.log)

## Shortening the repeated cue

Train new readers on each cue size. Hold the 2,048-byte context,
budget and training draws fixed across readers. Dense uses full
projections and exact causal attention. Exact changes the projections
to the alternating groups in [F143](../00143-crossed/README.md).
Cross uses those same groups with nearby bytes and pooled history.
Local zeros the remote slots throughout training. Erased zeros them
only when reading with the trained Cross checkpoint.

Correct answers out of 512 at the final checkpoint. Each row marked
“both” reports the same counts for seeds 1471 and 1472.

| Copies | Reader | Start | Block 1 | Block 5 | Block 9 |
|---:|---|---|---:|---:|---:|
| 128 | Dense, Exact and Cross | both | 512 | 512 | 512 |
| 128 | Local and Erased | both | 64 | 64 | 64 |
| 16 | Dense and Exact | both | 512 | 512 | 512 |
| 16 | Cross | 1471 | 300 | 315 | 314 |
| 16 | Cross | 1472 | 512 | 512 | 512 |
| 16 | Local and Erased | both | 64 | 64 | 64 |

At 16 copies, Cross began with 64/512 at every distance for both
starts. Removing its summaries after training returned it to that
score. With summaries present, the weaker start learned digit 5
on 192/192 held sets but digit 3 on only 2/192. It missed at least
two answers on every set. Its training loss was still 2.080 nats
on batch 320, then 0.890 on batch 480. The other start reached
0.113 and 0.0001 at the same checks. These are individual batches.
A difference in when learning begins could matter at this budget.

Only 128 copies passed on both starts. The registered diagnosis
required Exact at or above 90%, Cross below 90% and a gap of at
least ten percentage points on both starts at the same distance.
No distance met that rule. One perfect start establishes that
16 copies can survive. It leaves reliability open.

## Why the one-byte comparisons stopped

[F145](../00145-rare-cue/README.md) asked for the first of two
digits. Here only one digit occurs on the singleton tasks. In one
condition the rest of the context contains uppercase filler and the
query. In the other, a random lowercase letter a–h replaces one
filler byte in the next block. A reader can use character type to
find the answer. This removes the need to distinguish digits by order.

Eight alternatives share all bytes outside the answer. A set
includes each answer 0–7 exactly once. For evaluation only, map the
letter a–h to an index 0–7 and also score the seven alternatives
whose answer differs from that index. The reader has no reason to
know this mapping. Report these counts separately to rule out a
score inflated by coincidences.

Require 90% for every distance both overall (461/512) and on
conflicting indices (404/448). Test each level independently.
Dense passed all four levels perfectly on the separate pilot.
A failure on either main start stops that level immediately.

| Single-digit probe | Block 1 | Block 5 | Block 9 |
|---|---:|---:|---:|
| Clean, pilot 1470 | 512/512 | 512/512 | 512/512 |
| Clean, main 1471 | 256/512 | 256/512 | 256/512 |
| With letter, pilot 1470 | 512/512 | 512/512 | 512/512 |
| With letter, main 1471 | 383/512 | 384/512 | 384/512 |
| Conflicts only, pilot 1470 | 448/448 | 448/448 | 448/448 |
| Conflicts only, main 1471 | 335/448 | 336/448 | 336/448 |

At initialization, 1471 predicted 6 across both singleton probes.
After training without a lowercase letter, it made the same
four-way distinction on all 192 held sets. For answers 0 through
7 it guessed **6, 6, 2, 6, 6, 5, 6, 7**. Five inputs produced
the same answer. With the lowercase letter the usual pattern was
**0, 1, 1, 3, 4, 1, 6, 7** on 190 sets. These errors are consistent
across distance. The pilot and main runs changed initialization,
training stream and held fillers. They establish that a clean
digit is learnable at this budget and that acquisition can fail.
They cannot determine which change caused the failure.

Both singleton tasks stopped before 1472 or any packed fit. Neither
the letter's effect across starts nor pooling's effect on isolated
digits can be inferred from these results.

## Inputs, costs and checks

Use [F143](../00143-crossed/README.md)'s four-layer width-256
readers, fixed sinusoidal positions and a tied input and output
table. Each context has 2,048 bytes. Put a run of the answer
in a random fitting position within block 1, 5 or 9, counting
from one. End each input in a question mark, where the tied
logits for digits 0–7 provide the score. Each fit gets 480
updates of eight shuffled answers sharing fresh filler. Filler
and answer order match between tasks and readers within a seed.
Score before updating by cross-entropy with fused AdamW at 0.001,
betas 0.9 and 0.95, weight decay 0.05 and gradient clipping at 1.
Use FP32 parameters and BF16 Flash attention on the RTX 3090.

Use a separate pilot per task with seed 1470 and probe 147900.
Main starts share probe 147999 with 64 new sets of eight answers
per distance. The 512 answers per distance share 64 fillers.
Each set supplies eight paired outcomes. Evaluation never updates
the weights.

The following forward counts are per sequence over four layers.
One MAC denotes a multiply and accumulate. Projection work includes
the feedforward layers. Add 65,536 MACs for the tied final readout.
Time is a descriptive median over completed main fits for the two
repeated tasks only. Each fit includes training and synchronization
and excludes probe evaluation and device transfer.

| Reader | Parameters | Projection MACs | Attention MACs | ms per update |
|---|---:|---:|---:|---:|
| Dense | 3,215,872 | 6,442,450,944 | 4,297,064,448 | 16.16 |
| Exact | 1,643,008 | 3,221,225,472 | 4,297,064,448 | 18.44 |
| Local | 1,643,008 | 3,221,225,472 | 824,180,736 | 19.66 |
| Cross | 1,643,008 | 3,221,225,472 | 824,180,736 | 23.64 |

The attention counts include the four older slots per query
on Local and Cross. They exclude pooling. Cross also reduces
4,194,304 key and value scalars to 32,768 block means, scans
them by block, then forms 131,072 summary scalars by prefix
differences and division, including empty slots. Timings include
this work. These are single training runs on a shared host,
with no speed conclusion.

All 51 admission checks passed. The oracle read every digit.
Rotation and copying the conflicting letter index both scored
zero. Suffixes matched across alternatives and stayed disjoint
between training and probes. The lowercase replacement was the
only change in all 14,592 paired clean and letter examples.
Edits to the future changed no earlier logits on the GPU.
Reference contraction and gradient errors stayed below 9 × 10⁻¹⁶.
Within each Local or erased Cross fit, the digit logits were
identical across all eight alternatives in each set.

## Reproduction and next test

Use the LLM environment with PyTorch 2.10.0+cu128 and PCI-order
device 0. Use a fresh output folder. Inspect setup before requesting
admission in a new authorized campaign.

```sh
cd llm-fundamentals/00147-typed-cue
out=$(mktemp -d)/001_typed_cue
make preflight OUT="$out"
# After admission
make run verify page OUT="$out"
```

The [audit](../dev/typed_cue_verify.py) rebuilt the draws and
reproduced all predictions from 22 checkpoints including four pilots.
This is a self-review with separate data generation and scoring,
sharing the F143 inference implementation. The [viewer](../dev/typed_cue_page.py)
also shows the Dense runs on stopped tasks. All 78 chart values
matched the saved counts in [browser checks](/home/user/data/research/llm-fundamentals/exp_00147/browser.log).
Both topic test runs and all nine Python tests passed.
[Archive checksums](/home/user/data/research/llm-fundamentals/exp_00147/results.sha256)
cover the weights, measurements and logs. The closed exam stayed sealed.

**Proposed next test.** Compare a fixed progression from 128 to
16 to one copy with direct singleton practice at equal updates
and identical filler. Keep the failing Dense start. Measure every
digit before testing a different way to read pooled history.
