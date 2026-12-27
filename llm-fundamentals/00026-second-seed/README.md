# F00026 · Does bank growth protect Shakespeare on a second seed?

**Complete · 2026-12-27** · [Plan](../tasks/00013-second-seed.md) · [Training](../dev/tiny_experts.py) · [Analysis](../dev/seed_comparison.py) · [Makefile](Makefile)

**The retention result did not repeat.** The 100-unit groups cleared the original threshold by
0.00009 bits per byte on seed 2701. On seed 2702, a tenfold larger bank left them slightly worse
on Shakespeare. No width passed the growth test on both seeds. Individual units learned stories
better than 100-unit groups in all four comparisons and also lost more of their starting skill.

[Compare seeds and checkpoints](/home/user/data/research/llm-fundamentals/exp_00026/comparison.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00026/summary.json)

## Repeat the original training

Use the [small](../00022-tiny-experts/README.md) and [wide](../00023-wide-bank/README.md) setups.
Change the seed from 2701 to 2702, changing both initialization and order of training blocks.
Within each seed the batches match. Each routed model learns Shakespeare for 1,536 updates, then
TinyStories for 2,048 without Shakespeare examples. Each validation score covers the same 65,536
held-out target bytes. All variants reached the end. Lower bits per byte (BPB) is better.

| Seed 2702 | Group width | Shakespeare at switch | Shakespeare after | Increase | Stories after |
|---|---:|---:|---:|---:|---:|
| Dense | — | 2.6208 | 4.0047 | 1.3839 | 1.5789 |
| 2,000 units | 100 | 2.5681 | 4.1508 | 1.5827 | 1.5491 |
| 2,000 units | 10 | 2.5134 | 4.2361 | 1.7227 | 1.5398 |
| 2,000 units | 1 | 2.4827 | 4.2257 | 1.7431 | 1.5254 |
| 20,000 units | 100 | 2.6304 | 4.1707 | 1.5403 | 1.5354 |
| 20,000 units | 10 | 2.4854 | 4.1657 | 1.6803 | 1.4806 |
| 20,000 units | 1 | 2.4034 | 4.1631 | 1.7597 | 1.4685 |
| Fresh dense on stories only | — | — | 4.4016 | — | 1.7136 |

## Change when growing the bank

The first two columns of differences favor positive numbers. The third is the price paid on
stories, so a negative number is an improvement. The decision uses unrounded values.

| Seed | Width | Final Shakespeare gain ≥0.05 | Less forgotten ≥0.05 | Story cost ≤0.02 | All three |
|---|---:|---:|---:|---:|---|
| 2701 | 100 | +0.05009 | +0.09838 | +0.01799 | Yes |
| 2701 | 10 | −0.08552 | −0.11474 | −0.01950 | No |
| 2701 | 1 | −0.08110 | −0.09503 | −0.05365 | No |
| 2702 | 100 | −0.01995 | +0.04238 | −0.01367 | No |
| 2702 | 10 | +0.07037 | +0.04240 | −0.05920 | No |
| 2702 | 1 | +0.06264 | −0.01661 | −0.05690 | No |

The wide bank on seed 2702 is a useful warning about comparing only final scores. Individual units
began 0.2270 BPB ahead of the groups of 100, then lost almost that entire advantage. They finished
0.0076 ahead despite forgetting more. In the other three comparisons with those groups the
individual units finished behind on Shakespeare. Two seeds are enough to reject repeatability under
the stated test. They cannot estimate an average effect precisely or separate initialization from
the order of examples.

## Reproduction

Use the same training data and venv as F00022 and its archive plus F00023's for the comparison.
From this directory run `make test run verify page OUT=/tmp/second26` on a CUDA host. The same
PyTorch trainer handles both sizes. The older source differs in suite selection and reporting,
and its original verifier was updated to count routes on the training device. We reloaded every
new endpoint, verified the fixed probes, model hashes and route checks, and independently checked
112 post-switch probe values for the two seeds using the saved block losses. The decision uses
ordinary predictions only.
