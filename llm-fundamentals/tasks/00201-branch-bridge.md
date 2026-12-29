# F213 · Train with a few exact attention windows

**29 December 2026** · [F210 frozen intervention](00198-span-probe.md)
· [F202 architecture](00190-branch-long.md) · [F201 pilot](00189-branch-pilot.md)

The initial Key fit has good ordinary loss and very little medium
recall. Can a reader trained with one wider layer close that gap?
First qualify the operators and check training speed. No decisions
about memory from this short pilot.

## Fixed before testing

Choose one layer from F210. Take the layer with the most strict
medium successes on 1461, breaking ties towards the output.
Respect that rule even if no layer clears the 80% criterion.
No training on the name task. Require F210 verification. Its result
is a design input. Those stories will be development evidence.

1. **Narrow** replaces the selected layer of Key with exact
   attention to the previous 128-byte block and the causal part of
   the current one. This removes both remote summaries and zero
   slots from this layer. The other three layers retain F202 Key.
2. **Bridge** changes only that one layer from one to four previous
   blocks. All other layers, including their attention to the
   whole prefix through two representatives per interval, stay fixed.
3. **Local4** gives every layer four exact previous blocks and
   no summaries. This control has no unbounded paths. A success
   here alone would not show any distant memory from the tree.

Use F210's overlapping rectangular calls. Count actual causal and
allocated slots. Test altered future tokens, direct gradients, shape,
nonzero movement, equality of starting parameters across readers,
and deterministic AdamW after restoring a 100-step captured graph.
Check uniform loss and the same data, order and validation hashes
as the F201 Dense control. Abort on any failed admission, nonfinite
quantity or more than 18 minutes per command.

## Training

Reuse the F201 training loop and its verified Dense and Key baseline
records from the same 4090. Same 3,215,872 weights, F151 normalization,
schedule, initialization 1461 and 6,000 updates of two 8K sequences.
Use BF16 Flash attention, deterministic algorithms and CUDA Graphs.
Check validation bits per byte after 500, 1,200, 3,000 and 6,000.
Verify all final losses on reloaded weights using FP64 normalization.
The entire 64-row validation set is open. No report or exam here.
Time each 100-update window, excluding graph setup, validation and
checkpointing. The Dense and Key reference timings are historical,
so report clock and environment limitations.

Each reader must beat the training bigram, finish within 0.15
bits/byte of F201 Dense and deliver at least 1.25× its throughput.
Bridge is primary. Stop any candidate missing this pilot before
long training. Give Bridge and Narrow priority as a controlled pair
if qualified. Treat Local4 separately as a finite-window reference.
