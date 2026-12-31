# F468 · Generate subwords through a growing tree

[F458](../00458-recsa-latency/README.md) captured 64 known positions.
[F464](../00464-recsa-compact/README.md) reduced memory at a cost in
path agreement. Can we run the lower precision tree for an arbitrary
number of generated IDs within capacity by reusing one CUDA graph per
possible number of parent updates? Avoid capturing a graph per position.
Require identical results to the same lower precision reader in eager
mode. Separately check whether the rounded cache changes samples versus
the original higher precision tree, on identical draws.

## Protocol

Freeze F420's tree, with F464 prefill and cache semantics. For capacity
1,024, 4,096, 16,384 and 65,536 take the first eight F456 report windows,
separately truncated as in F464. At capacity n, prefill n − 256 inputs,
append the next real ID and then use only sampled predictions. Generate
256 new IDs. Repeat once at 262,144 on the beginning of the open report
stream for 2,048 generated IDs. Do not stop at story boundaries or remove
special IDs. Generate from all 10,000 logits at temperature .85 with
fixed independent Gumbel draws per token and vocabulary ID, shared across
arms. Precompute noise separately from the reader. Save the exact prompts
by offset, seeds, distributions' fingerprints and generated IDs.

Hold graph capture count to at most the number of tree levels for
each capacity. Let the CPU know only how many steps have elapsed
for choosing the graph. Use CUDA positions for memory addresses,
parent updates and the walk. Sample on the device and keep the selected
word there. Capture can be reused across positions. Verify logits, choices
and every new KV entry against ordinary indexed Python updates of the
compact reader. Independently sample on CPU using the stored logits and
the same random numbers. Check prior cells are unchanged, unused cells
cannot affect choices, graph writes cascade across all levels and the
graph actually reacts to an altered draw. Test the 8, 64, 512 and 4096
boundaries including the first update at each depth.

A technical success requires exact agreement on every forecast, every
selected word and the live caches under identical precision at every
length, with the capture budget above. Report a miss or abort on a
failed check. On each separate full precision comparison report
first divergence and count continuations still identical after
16, 64 and 256 draws. Give the same counts on the longer sample.
These are paired generation trajectories, with no assertion about
which story is better. This is a correctness test ahead of timing.
Replay all prompts in a fresh process and independently audit metadata,
counts, samples, causal offsets, fingerprints and decisions on CPU.
Use open text only. No updates.
