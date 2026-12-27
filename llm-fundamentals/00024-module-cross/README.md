# F00024 · Which old parts can still work with the new model?

**Complete · 2026-12-27** · Source `exp/00024` · [Plan](../tasks/00011-module-cross.md) · [Evaluation](../dev/module_cross.py) · [Makefile](Makefile)

**None of 24 mixtures came close to keeping both skills.** Restoring the old feedforward
bank recovered 42.03% of the Shakespeare loss increase in the model selecting individual
units, compared with 5.61% in the dense control. The most effective mixture recovered
79.69% but cost 1.6150 bits per byte on TinyStories. Even the cheapest swap cost 0.3856,
well above the budget of 0.10.

[Swap components interactively](/home/user/data/research/llm-fundamentals/exp_00024/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00024/summary.json) · [Block measurements](/home/user/data/research/llm-fundamentals/exp_00024/blocks.json)

## What was swapped?

For each of the four continuing [F00022](../00022-tiny-experts/README.md) models we took
its own weights after 1,536 Shakespeare steps, then again after 2,048 additional story steps.
We assembled all eight combinations of the following three parts, including both intact
checkpoints. The models stayed frozen. Each made its own choices on the same 65,536 open
next-byte targets per corpus. No optimizer state or corpus label entered a forecast.

| Key | Weights restored to the Shakespeare checkpoint | Dense parameters | Routed parameters |
|---|---|---:|---:|
| E | Tied input and output embedding plus position vectors | 49,152 | 49,152 |
| F | Both projections of the middle feedforward bank | 51,200 | 512,000 |
| R | All attention and normalization plus the two other feedforward blocks | 461,824 | 461,824 |

In the routed models the bank itself produces the activation scores that select the
winning groups. Replacing F can therefore change both the selections and their values.

## How much came back?

Lower bits per byte (BPB) means better prediction. Each entry shows **Shakespeare BPB /
TinyStories BPB**. The column headings give the number of groups and units per group.
Every model uses 200 active middle units per byte.

| Old parts | Dense | 20 × 100 | 200 × 10 | 2,000 × 1 |
|---|---:|---:|---:|---:|
| None, final model | 4.3309 / 1.5581 | 4.1837 / 1.5334 | 4.2760 / 1.5099 | 4.2832 / 1.5236 |
| E | 3.8381 / 2.0882 | 3.8147 / 2.2141 | 3.9327 / 2.1222 | 3.8815 / 1.9092 |
| F | 4.2356 / 2.0493 | 3.7444 / 2.4481 | 3.6126 / 2.7109 | 3.5062 / 2.6622 |
| R | 3.3872 / 2.9845 | 3.6315 / 2.6549 | 3.9452 / 2.3960 | 3.7606 / 2.2698 |
| E + F | 3.7386 / 2.5480 | 3.6726 / 3.0942 | 3.5581 / 3.1937 | 3.2895 / 2.9494 |
| E + R | 3.0214 / 3.0834 | 3.0092 / 2.6670 | 3.2338 / 2.4788 | 3.1679 / 2.3432 |
| F + R | 3.0267 / 3.2954 | 3.0064 / 3.2392 | 2.9005 / 3.1795 | 2.8099 / 3.1386 |
| E + F + R, old model | 2.6329 / 3.3225 | 2.5582 / 3.2909 | 2.4834 / 3.2330 | 2.4344 / 3.1927 |

Recovery is the Shakespeare BPB reduction relative to the final model divided by the
increase from the old model to the final one. Cost is the extra story BPB relative
to the final model. The plan required at least 80% recovery and at most 0.10 BPB
cost to flag a mixture for further study.

| Model | Recovery with E | Recovery with F | Recovery with R | R gain minus F gain, BPB |
|---|---:|---:|---:|---:|
| Dense | 29.02% | 5.61% | 55.58% | +0.8484 |
| 20 × 100 | 22.70% | 27.03% | 33.97% | +0.1130 |
| 200 × 10 | 19.15% | 37.01% | 18.45% | −0.3326 |
| 2,000 × 1 | 21.73% | 42.03% | 28.27% | −0.2544 |

R alone beat F alone by at least 0.10 BPB in two of four models, short of the planned
three. Only R in the dense model cleared 50% by itself. Effects depend on what is left
in place. In the 200 × 10 model, E alone saved 0.3433 BPB, yet adding E when F was
already restored saved just 0.0545. Treating these percentages as shares of memory
stored in each part would double count some effects.

## Can the earlier choices help after restoring F?

Use only the first 8,192 Shakespeare targets, the subset where F00022 saved its original
winning groups. Keep the weights fixed within each comparison. Force the historical
group indices for each context instead of allowing the current model to select them.
A positive gain means forcing improved prediction. The dense control has no choices.

| Model | Final BPB, natural → forced | Gain | F restored BPB, natural → forced | Gain |
|---|---:|---:|---:|---:|
| 20 × 100 | 4.0701 → 4.0797 | −0.0097 | 3.6799 → 3.6464 | +0.0336 |
| 200 × 10 | 4.1825 → 4.0791 | +0.1034 | 3.5318 → 3.6277 | −0.0959 |
| 2,000 × 1 | 4.1972 → 3.9719 | +0.2253 | 3.4760 → 3.4108 | +0.0652 |

The old choices **hurt** once the 200 × 10 bank returned. One possible explanation is
that the inputs arriving at this bank had changed. We cannot identify the cause by
swapping entire modules. Reuse of the same open probes, unequal module sizes and
one seed (2701) also limit interpretation. A next test could freeze F or R during the
switch and check whether the unfrozen parts still learn stories at a comparable rate.

## Reproduction and checks

Use the F00022 archive with its checkpoints, saved routes and summary, the original
Shakespeare text and TinyStories shard 00. See [F00022 setup](../00022-tiny-experts/README.md#checks-and-limitations).
Run from this directory with Python 3.12 and PyTorch 2.10.0+cu128 in the development
environment. The script and Makefile disable CUDA. The run uses FP32, eight CPU threads,
and no training.

```bash
make test run verify page OUT=/tmp/reproduce-f24
```

Use a new output directory. Override `SOURCE` with another F00022 results directory if
needed. The [tests](../dev/test_module_cross.py) check the partition, all combinations,
causal masking, loss against direct double-precision log probabilities and route alignment.
We checked hashes and intact endpoints before scoring the hybrids. Across both domains
the maximum absolute differences from the original GPU measurements were below 0.000006 BPB
and at most one correct byte out of 65,536. A second CPU pass from the archived checkpoints
matched all 64 corpus evaluations and six route interventions block for block.
