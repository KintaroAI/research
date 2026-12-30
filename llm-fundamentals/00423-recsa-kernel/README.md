# F423 · Fusing the tree walk helped, but Dense led through 32K

**The implementation target passed. The 32K speed target failed.**
[Design](../tasks/00411-recsa-kernel.md) · [Gates](../tasks/00411-recsa-kernel.json)
· [Triton walk](../dev/recsa_walk.py) · [Reader](../dev/recsa_kernel.py)
· [Benchmarks](../dev/recsa_bench.py) · [Checks](../dev/walk_checks.py)
· [Tests](../dev/test_recsa_kernel.py) · [CPU audit](../dev/audit423.py)
· Source `4fb76622` · `exp/00423`
· [Timing and accuracy](/home/user/data/research/llm-fundamentals/exp_00423/001_kernel/verified.json)

**At 1,024 subwords, prefill through the final hidden state fell from
82.82 to 7.07 ms. FlashAttention Dense took 3.00 ms.** At 32,768
the fused implementation still took about 7% longer than Dense.
A lower count of attention scores does not guarantee lower elapsed
time. The fused walk does sorting, accesses irregular addresses
and spends work building summaries. It also budgets 64 lanes at
every level even for a partial set. These small-model costs differ
from the [large RecSA implementation](https://arxiv.org/html/2611.07232v1).

## What changed

Keep the frozen [F415](../00415-recsa-pool/README.md) backbone
and learned keys. Pool in PyTorch, pack K and V by level, then
give each query and head its own Triton program. It uses local
rotary scores, compacts eight selected branches in order and
accumulates one softmax online. It can discard a candidate's
vectors as it finishes its level. No all-pairs matrix or dense
teacher is used in the tree. The number of levels increases
logarithmically, and building the complete tree is linear in
input length. This implementation covers prefill. It does not
supply a fused backward pass or an incremental decode cache.

## Accuracy check at the trained length

On the 512 F415 edits Fused scored 79, 62 and 145 wins by band,
286 total versus the original 285. Five paired outcomes changed,
exactly the permitted maximum. The original language cost was
2.41131 bits per ID and Fused cost 2.41118 over 65,536 targets,
a change of −.00013 within .005. This is numerical agreement
under the declared tolerances. Exact decisions can change
when reduction order, rounding or near ties affect routing.
The two timing passes reproduced the same Fused predictions.

## One RTX 3090, batch one, all four layers

Columns show both independent median times in milliseconds, then
peak allocated memory above the starting allocation in MiB. Include
input lookup, rotary work, pooling, packing, attention and the
remaining Transformer operations through the final normalization.
Reuse stored rotary tables. The vocabulary head, measured separately
on one 1,024-position tile, took .129 and .130 ms.

| Subwords | Dense ms | Fused ms | Dense MiB | Fused MiB | Mean valid scores per head | Padded lanes |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 3.004 / 3.007 | 7.066 / 7.129 | 9.38 | 11.88 | 113.75 | 192 |
| 4,096 | 3.117 / 3.023 | 7.395 / 7.339 | 36 | 44 | 149.56 | 192 |
| 8,192 | 6.712 / 6.719 | 14.188 / 14.227 | 72 | 88 | 174.03 | 256 |
| 16,384 | 16.893 / 17.034 | 26.665 / 26.725 | 144 | 176 | 190.02 | 256 |
| 32,768 | 49.484 / 49.554 | 52.857 / 52.974 | 288 | 352 | 210.01 | 256 |

Reference gather at 1,024 took 82.817 and 82.907 ms with 40.69
MiB peak additional allocation. Fused beat it by 11.72× and 11.63×.
The crossover test required Fused to beat Dense by 10% in both
32K runs. It failed twice. Test beyond this length separately.
Predictive accuracy above 1,024 is unmeasured here.

## Verify

Set a fresh OUT and F146 CACHE in the [Makefile](Makefile) environment
with F415 and its inputs present. Use `make test preflight`, inspect the
gate results, then `make run verify` on a free GPU 0 with Triton 3.6.
The first process writes the raw predictions and one timing log.
The second checks predictions and repeats timing in reverse starting
order before writing the joint score. The CPU audit checks both logs,
name decisions, language cost and speed verdicts. Each pass warms
five times, then uses 12 alternating blocks of three eager calls
timed with CUDA events. Compilation is excluded.

Three tests and seven gate groups passed. On a real 1,024-token
window an independent rotation and ranking check found no incorrect
top-eight sets in 32,768 nonterminal decisions. It also checked equal
keys, mandatory expansion and partial prefixes. Maximum absolute
error on random controls through 4,097 was under .000002. The planted
and damaged cases and suffix checks passed. This is a self-review.
The study used only open data. Both development suites passed.
