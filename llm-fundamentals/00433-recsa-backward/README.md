# F433 · Training through the selected branches took one ninth the time

**Both matched repeats passed.**
[Plan](../tasks/00421-recsa-backward.md) · [Gates](../tasks/00421-recsa-backward.json)
· [Derivative](../dev/recsa_grad.py) · [Checks](../dev/recsa_gradient_checks.py)
· [Training](../dev/recsa_backward.py) · [Tests](../dev/test_recsa_backward.py)
· [Audit](../dev/audit433.py) · Source `c273fff0` · `exp/00433`
· [Results](/home/user/data/research/llm-fundamentals/exp_00433/001_backward/verified.json)

**A continuation through the chronological tree fell from 187.53
seconds to 20.66 and 20.82 seconds.** Peak allocated memory fell
from 8.80 to .79 GiB. At this short length, dense attention was
still faster. The change makes longer sparse training practical.

## Keep less state for differentiation

Run the [F423](../00423-recsa-kernel/README.md) kernel, storing
the FP32 result and the eight chosen parents at each internal
level. Keep the query, keys, values and rotary table. Reconstruct
the scores on the selected branches when computing derivatives.
For each included value, the derivative of its score uses the
upstream gradient dotted with its difference from the output,
multiplied by its attention weight. Add the weighted contributions
to keys and values with FP32 atomic additions. PyTorch propagates
those derivatives through the frozen learned pooling operations
into the earlier representations. Branch choices are discrete
and receive no derivative, just as in F420.

Start each trial at F258 on the same 3,276,800 targets and AdamW
schedule as [F420](../00420-recsa-adapt/README.md). Every step
uses four 1,024-token rows. Terminal scoring always uses F420's
original implementation for a common readout. All speed numbers
are for 800 updates on one RTX 3090, with validation, saving
and warmup outside the clock. F420 rows come from its archive.

| Reader | Seconds | Peak GiB | Medium, far, transfer | Wins /512 | Bits per ID |
|---|---:|---:|---|---:|---:|
| Dense | 9.56 | .75 | 118, 95, 164 | 377 | 2.02296 |
| Tree, eager | 187.53 | 8.80 | 105, 95, 177 | 377 | 2.12017 |
| Tree, fused 1 | 20.66 | .79 | 106, 96, 177 | 379 | 2.11963 |
| Tree, fused 2 | 20.82 | .79 | 104, 95, 176 | 375 | 2.11976 |

| Validation bits | Start | 100 | 400 | 800 |
|---|---:|---:|---:|---:|
| Eager | 2.40550 | 2.17342 | 2.14922 | 2.13119 |
| Fused 1 | 2.40560 | 2.17321 | 2.14788 | 2.13115 |
| Fused 2 | 2.40560 | 2.17342 | 2.14759 | 2.13021 |

The two reader continuations had 9.08× and 9.01× training
throughput relative to the eager tree and used 8.98% of its peak
memory. Both kept the prediction tolerances. Reduction order,
atomic accumulation and near ties can alter training trajectories.
These are two executions of one seed. The four-win difference
does not show that one implementation learned a better model.

## Reproduce and check

Use the [Makefile](Makefile) on GPU 0 with the F146 CACHE,
F415, F420, F423 and a fresh OUT. Run `make test preflight`,
inspect setup, admit and run `make run verify`. Use Triton 3.6
and PyTorch as recorded in setup. The first derivative qualification
took 25.95 seconds including compilation, independent autograd
and GPU work. A disposable batch took .43 seconds after those
checks. The main process spent 1.63 seconds on its own warmup.
These are measured setup costs with the local compiler cache.

All six setup groups passed. Relative L2 error on identical
routes was below .000001 in FP32 across outputs and query, key
and value gradients, including a tied-key test. With BF16 values
the maximum was .004781 on the 4,096-token value gradient,
close to the .005 limit. The two first-step losses were 1.84040
and 1.84055 nats. Masked future gradients were zero.

A fresh process reevaluated every saved checkpoint and terminal
array. The CPU audit checked the schedules, stored weights, scores,
memory and speed. Both development suites passed. The randomized
derivative test covers lengths up to 4,096. Longer training and
larger batches require new checks. No closed exam access.
