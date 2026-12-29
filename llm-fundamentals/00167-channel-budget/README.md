# F167 · Smaller Dense wins the time and parameter controls

**Negative for the wider readers · 29 December 2026** · Source `exp/00167` · Trainer `a120f87b` · [Plan](../tasks/00155-channel-budget.md) · [Explore time and loss](/home/user/data/research/llm-fundamentals/exp_00167/001_budget/comparison.html) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00167/001_budget/verified.json)

**Dense 512 beat Cycle 2,048 using about the same number of weights.**
On the 4090 it scored 0.85530 and 0.85875 bits per byte in 68
seconds. Cycle took 191 seconds and scored 0.91881 and 0.91857.
At similar time, Dense 1,024 spent another 13 seconds and improved
on Cycle by 0.111 and 0.109 bits per byte. All seven comparisons
favored the compact reader under the joint time and quality rule.

## Controls

Keep the [F166 trainer](../dev/channel_stories.py) and rerun the
same 20,000 training batches on the original device at reduced
Dense widths. For each type of wider reader, choose the width
in multiples of 128 that comes closest in parameter count.
The primary pair, Cycle 2,048 against Dense 512, has 13,144,064
versus 12,723,200 parameters. Dense 1,024 on the 4090 also tests
a similar elapsed budget, chosen using [F165](../00165-channel-cost/README.md).
Width determines the number of 64-channel heads, residual size and
cost of full attention. This complements the same-width comparison.
All readers see ordinary causal context throughout.

## The ten additional Dense fits

First column identifies the original width and its GPU, 1,024 on
the 3090 or 2,048 on the 4090. Each cell lists starts 1461 / 1462.
Training times exclude evaluation, initialization and checkpoint I/O.

| Original | Control | Parameters | Bits/byte | Accuracy % | Seconds |
|---:|---|---:|---:|---:|---:|
| 1024 | Dense384 | 7,183,104 | 0.88949 / 0.90331 | 80.44 / 80.15 | 113.5 / 115.1 |
| 1024 | Dense512 | 12,723,200 | 0.85575 / 0.85846 | 81.11 / 81.07 | 159.7 / 160.0 |
| 2048 | Dense1024 | 50,612,224 | 0.80758 / 0.81003 | 82.11 / 82.05 | 203.9 / 204.1 |
| 2048 | Dense512 | 12,723,200 | 0.85530 / 0.85875 | 81.13 / 81.08 | 67.8 / 68.1 |
| 2048 | Dense768 | 28,521,984 | 0.82227 / 0.82486 | 81.81 / 81.77 | 134.5 / 135.0 |

## Paired decisions

Each row compares the wider grouped reader with the named Dense model.
A positive gap favors Dense. A ratio above one means the grouped model
took longer. To win, one reader must save at least 10% time while
within 0.05 bits per byte or improve loss by at least 0.05 at up
to 10% more time on both starts. The last row is the extra time
comparison. Inspect both metrics for open tradeoffs.

| Pair | Wide − Dense bits/byte | Wide / Dense seconds | Decision |
|---|---:|---:|---|
| Cycle1024-Dense384 | +0.03321 / -0.00432 | 2.036 / 2.028 | compact |
| Fixed1024-Dense384 | +0.17286 / +0.13923 | 1.937 / 1.909 | compact |
| Butterfly1024-Dense512 | +0.05670 / +0.05442 | 2.205 / 2.202 | compact |
| Cycle2048-Dense512 | +0.06351 / +0.05982 | 2.813 / 2.810 | compact |
| Fixed2048-Dense512 | +0.14976 / +0.12081 | 2.671 / 2.669 | compact |
| Butterfly2048-Dense768 | +0.03532 / +0.04282 | 2.309 / 2.305 | compact |
| Cycle2048-Dense1024 | +0.11123 / +0.10854 | 0.935 / 0.937 | compact |

The timing result has a simple constraint. Keeping the wide stream
also keeps 32 heads and the associated full attention and activation
traffic. Dense 512 has eight heads. Changing the partners still
helps against Fixed at the same width, as [F166](../00166-channel-stories/README.md)
showed. The practical advantage disappears when width is free to
change. On the 3090, Cycle 1,024 edged out Dense 384 by 0.00432 bits
per byte on start 1462 but took about twice as long. The joint rule
allows the faster model this small loss. Training time and byte
prediction alone cannot settle whether a wide model retains details.
[F168](../00168-channel-names/README.md) tests this separately.

## First validation crossing

Entries give observed steps and seconds, measured at the same intervals
as F166. A cutoff could have been reached between observations.
On the 4090 Dense 512 first passed 1.2 in 20 seconds, ahead of
Cycle 2,048 at 95–96 seconds and full-width Dense at 223 seconds.

| Original | Control | 1.5 bits/byte | 1.2 bits/byte |
|---:|---|---:|---:|
| 1024 | Dense384 | 4k · 22.5 / 4k · 23.0 | 8k · 45.1 / 10k · 57.6 |
| 1024 | Dense512 | 4k · 31.9 / 4k · 32.0 | 6k · 47.8 / 6k · 48.0 |
| 2048 | Dense1024 | 4k · 40.8 / 4k · 40.8 | 6k · 61.2 / 6k · 61.2 |
| 2048 | Dense512 | 4k · 13.5 / 4k · 13.6 | 6k · 20.3 / 6k · 20.4 |
| 2048 | Dense768 | 4k · 26.9 / 4k · 27.0 | 6k · 40.3 / 6k · 40.5 |

## Checks and limits

Every training run used four pre-norm layers, 4 × 512 inputs, fourfold
GeLU expansion, normalized Q/K, a tied byte table, BF16 Flash, FP32
weights, AdamW and the F166 peak rate of 0.0003. Sequence order and
rate vectors matched by hash. The first start ran in order of ascending
width, the other in descending order. Each fit saw 40.96M targets.
The 384- and 768-wide controls use six and twelve heads. A power of two
is unnecessary when there is no pairing schedule.

The extended Dense reader exactly matched the original starts and
predictions at 512 and 1,024. It passed the same known-score,
causality, normalization and changed-input graph tests. Independent
initializations and checkpoint reloads matched. Direct FP64 short
logits agreed within 4.62e-14. The largest rescoring discrepancy was
6.71e-08 bits per byte using independently rebuilt open streams and
FP64 log scoring. Accuracy counts matched exactly. Earlier checkpoints
are represented by their validation traces. The narrow runs happened
after the wide ones. Timing comparisons are device-specific. These
results concern short training on byte-level stories with no separate
hyperparameter search for each width.

## Reproduce

Use the topic environment, F165 and F166 results and the F146 corpus
as in [F166](../00166-channel-stories/README.md). Use fresh output.
Check [the gates](../tasks/00155-channel-budget.json) after setup.
WIDE selects the original GPU group. The driver selects the narrower widths.

```sh
make test
make preflight WIDE=1024
make preflight WIDE=2048
make admit
make run verify WIDE=1024 & first=$!
make run verify WIDE=2048
wait "$first"
make report page
```

See the [model and driver](../dev/channel_budget.py), [verifier](../dev/check_channel_budget.py)
and [viewer](../dev/show_channel_budget.py).
