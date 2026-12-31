# F464 · Round all live keys to BF16

**Forecast and storage passed. Routing stability failed.**
[Plan](../tasks/00452-recsa-compact.md) · [Setup](../tasks/00452-recsa-compact.json)

At 65,536 positions the compact cache needed **292.56 MiB**
versus 438.84 for [F456](../00456-recsa-append/README.md)
and 256 for dense. It gave the same first choice as the original
tree in 2,033 of 2,048 decisions. Only 814 kept every path.

## What changed

Round each key once on insertion, with no wider mirror.
Keep values in BF16 as before. Bulk prompt pooling runs in FP32
before storage. New groups of eight take stored child keys back
to FP32 for the learned pool and round the new parent on write.
Query arithmetic, tokenizer, reader and prompts stay fixed.
Append the final 256 true IDs of each of eight open windows
one at a time. Each step has 16 layer and head combinations.
A path changes if any selected group differs at any depth.

| IDs | KV MiB | First choice equal | All paths equal | Changed paths / 32,768 | Mean KL bits | Mean loss shift | p99 absolute shift |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4.56 | 99.02% | 1,344 | 980 | .00220 | −.00033 | .2454 |
| 4,096 | 18.25 | 99.02% | 1,320 | 1,004 | .00198 | −.00138 | .2160 |
| 16,384 | 73.13 | 99.17% | 985 | 1,623 | .00191 | +.00233 | .2056 |
| 65,536 | 292.56 | 99.27% | 814 | 1,974 | .00112 | +.00262 | .2091 |

Every length cleared the .01 mean KL and mean loss limits,
97% first-choice floor, .5 p99 limit and 1.15× dense KV budget.
No length reached 90% unchanged queries. At 65K the four depths
had 381, 622, 673 and 839 path changes with possible overlap.
Mean KL on queries with a change was .00165 versus .00032
without. Rounding also changes weights on an identical path.
This association cannot isolate the effect of switching.

Absolute target loss moved by over one bit on 1, 3, 2 and 1
decisions respectively. The largest shifts were 1.035, 2.977,
1.995 and 1.639 bits. Worst KL was .580, .748, .876 and .236.
These frozen, forced histories cannot establish free generation
quality, runtime, workspace cost or robustness to learning.

## Verification and reproduction

Zeroing input keys alone did not guarantee a tie after pooling
and rotation in an initial fixture. The corrected control also zeros
queries. Carry checks, future isolation, trace on/off equality and
F456 references passed. Fresh replay matched every array exactly.
The CPU audit recovered sizes, paths, loss and both decisions.

Use source `b4b51394` or tag `exp/00464` and the RTX 3090 setup
in [development](../CLAUDE.md). Restore F456 and its sources.
Run `make test preflight run verify OUT=/fresh/path CACHE=/path/to/tinystories`.
The archive under `~/data/research/llm-fundamentals/exp_00464/`
includes `001_compact/outputs.npz`, losses and path traces.
