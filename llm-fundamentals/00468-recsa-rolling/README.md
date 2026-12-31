# F468 · The tree can sample words as it grows

**Exact at fixed precision.** [Plan](../tasks/00456-recsa-rolling.md)
· [Checks](../tasks/00456-recsa-rolling.json) · [Generator](../dev/recsa_generate.py)
· [Evaluation](../dev/recsa_rolling.py) · [Tests](../dev/test_recsa_rolling.py)
· [CPU audit](../dev/audit468.py) · Source `b9b3b9e5` · `exp/00468`

**All 10,240 sampled choices, their full logits and cache contents
matched the ordinary compact tree.** A set of five small reusable
graphs advanced through 2,048 sampled positions to 262,144.
[F458](../00458-recsa-latency/README.md) had captured a fixed
sequence of positions with the next inputs provided.

## Advancing the cache

Prefill the [F464](../00464-recsa-compact/README.md) compact
cache. Append one last prompt ID and draw each next ID by adding
the same fixed Gumbel noise times .85 to the two methods' logits,
then taking the maximum across all 10,000 IDs. Only this sampled
ID is fed back. Keep the token and current index on the GPU.
The CPU knows when a group of eight is full and dispatches the
graph for that number of parent writes. The graph reads the
current position to decide where to store keys and values, what
to pool and how far back to search. Each cache has fixed capacity.
Another capacity may require a different set of graphs.

## When precision changes

Repeat with original FP32 keys. All values are BF16. A small
rounding difference can change a sample and hence the entire
future input. The table counts trajectories identical to FP32
through each cutoff. They all used the same noise as their twin.

| Capacity | Draws each | Prompts | Graphs | First 16 | First 64 | First 256 |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 256 | 8 | 3 | 8 | 5 | 0 |
| 4,096 | 256 | 8 | 3 | 8 | 5 | 0 |
| 16,384 | 256 | 8 | 4 | 8 | 5 | 1 |
| 65,536 | 256 | 8 | 4 | 6 | 5 | 0 |
| 262,144 | 2,048 | 1 | 5 | 1 | 0 | 0 |

The median common opening was 95 IDs over the 32 shorter tests.
All but one diverged within 256 choices. At 262K the first
difference was draw 24. At 65K the last 256 steps need no
graph for exactly four writes. The final cascade goes straight
to five. Smaller capacities reuse the same open stream at
different cutoffs. These trajectories are neither independent
replications nor a test of story quality. Free generation can
cross story boundaries. No timing claim here.

## Checks and reproduction

Vary unused cells and the first draw. Verify eager and graph
agreement, closed cells, prompt hashes and all carries. An early
version copied each slice separately to the CPU. Combining
adjacent transfers preserved the setup fingerprints. A repeated
setup correctly refused to overwrite its predecessor. Both logs
are retained. A new process reproduced all arrays. A CPU audit
recovered every draw in both precisions from the archived scores.

Use the F464 environment, RTX 3090 and its source archives.
Run `make test preflight run verify OUT=/fresh/path CACHE=/path/to/tinystories`.
The data at `~/data/research/llm-fundamentals/exp_00468/001_rolling/`
contain both sets of BF16 score bits, token IDs, seeds, offsets and
cache fingerprints. See the [offline examples](/home/user/data/research/2026-12-30-recsa/index.html#continuations).
