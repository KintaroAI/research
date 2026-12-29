# F213 · One exact layer can fit the training budget

**All three passed** · [Plan](../tasks/00201-branch-bridge.md)
· [Code](../dev/branch_bridge.py) · [Tests](../dev/test_branch_bridge.py)
· Source `09d98d8f` · `exp/00213`
· [Verified pilot](/home/user/data/research/llm-fundamentals/exp_00213/001_bridge/verified.json)

[F210](../00210-span-probe/README.md) found that the last layer
could use a wider window for recall in a frozen Dense reader.
Test the cost of **training** at that same layer. All candidates
use the same 3,215,872 parameters and initial values. Each update
has two 8K sequences. Run the first 6,000 steps of the original
100,000-step schedule, seed 1461. Each reader gets 98,304,000
byte targets. F151 Q/K normalization and Flash BF16 training inside
deterministic CUDA Graphs are unchanged.

* **Narrow** keeps F202 Key in the first three layers, with the
  current causal 128-byte block and the previous block in layer four.
  That layer has neither summary nor empty votes.
* **Bridge** extends the same fourth layer to four previous blocks.
* **Local4** keeps four previous blocks everywhere. Unlike the
  other two interventions, it has a finite path through the model.
* **Dense** and **Key** are the verified [F201](../00201-branch-pilot/README.md)
  records from the same GPU, stream and schedule. Key uses three
  projections for query, key and value, and represents each
  old interval with one unusual entry and one remaining mean in
  every layer.

## Short validation curves

Lower bits per byte are better. Training seconds sum synchronized
100-step windows excluding startup, validation and checkpointing.
Edge is the loss over the first 16 targets per block. Memory is
PyTorch peak allocated MiB. The controls are historical and the
GPU clock can vary.

| Reader | 500 | 1,200 | 3,000 | 6,000 | Edge | Byte accuracy | Seconds | Speed | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 3.3331 | 3.3124 | 2.9793 | 1.8212 | 1.8318 | 61.62% | 128.80 | 1.00× | 2650 |
| Key | 3.2860 | 2.8398 | 1.6003 | 1.2486 | 1.3905 | 73.02% | 76.75 | 1.68× | 2736 |
| Narrow | 3.2808 | 2.8529 | 1.6371 | 1.2811 | 1.4193 | 72.33% | 74.03 | 1.74× | 2615 |
| Bridge | 3.2884 | 2.8759 | 1.4683 | 1.1681 | 1.3126 | 74.63% | 76.01 | 1.69× | 2711 |
| Local4 | 3.3161 | 3.2601 | 1.7945 | 1.1744 | 1.1877 | 74.60% | 74.48 | 1.73× | 2698 |

Bridge lowered validation loss from 1.2811 for Narrow to 1.1681
for about two seconds more training. It was 1.69× as fast as
Dense and within 0.0064 bits/byte of Local4. Local4 had the
lowest edge loss. All three beat the bigram and Dense, within
the required 0.15 margin, and exceeded 1.25× Dense throughput.
Continue the matched pair and the finite-window control.

## Logical score pairs in one 8K sequence

Per head summed over the four layers. Causal includes the unit
empty votes of the Key layers where they apply. Rectangular counts
all lanes in each attention call. Both counts exclude projections,
summary generation and gradients.

| Reader | Causal | Rectangular |
|---|---:|---:|
| Narrow | 6,586,368 | 8,667,136 |
| Bridge | 9,584,640 | 11,763,712 |
| Local4 | 18,235,392 | 20,709,376 |

For fixed block size, the exact attention layer is linear in
sequence length. Key retains O(n log n) work over n positions and
a path from any old position through its summaries. Local4 is linear
at fixed width. Projection costs as a function of width remain.

## Checks and reproduction

Five tests, the shared suite and independent FP64 loss normalization
on all 64 validation rows passed. Each candidate passed the future
edit check and repeated the next update with identical parameters
and optimizer buffers after restoring a 100-step checkpoint.
The verifier also checks counters, initialization, draw order and
all checkpoint hashes. Only validation was measured. This pilot
does not measure the use of remote evidence or settle final loss.

Use F146, F157, F199, F201 and F210 on a 4090. Require admission
before continuing.

```sh
work=$(mktemp -d)
make OUT="$work" CACHE=/tmp/tinystories-f146 test preflight
make OUT="$work" CACHE=/tmp/tinystories-f146 run verify
```
