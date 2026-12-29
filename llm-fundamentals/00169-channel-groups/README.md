# F169 · Larger groups help, but the best schedule depends on width and start

**Inconclusive primary test · 29 December 2026** · Source `exp/00169` · Trainer `77b6d79d` · [Plan](../tasks/00157-channel-groups.md) · [Inspect pairing schedules](/home/user/data/research/llm-fundamentals/exp_00169/001_groups/comparison.html) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00169/001_groups/verified.json)

**At width 1,024 the two starts gave opposite decisions.**
Cycle256 recovered 71% of the gap on one start and only 19%
on the other. Changing partners once per layer lost by 0.047
bits per byte on the first and won by 0.050 on the second.
At 2,048 both starts favored changing partners after every map.
That recovered 62–64% of the gap and took about 226 seconds
against 743–744 seconds for Dense at that width.

## Local width and partner changes

[F166](../00166-channel-stories/README.md) paired 64-channel bundles.
Cycle now pairs 128-channel bundles. Each 256-wide group has four
heads and doubles the local fan-in. A head still has 64 channels.
With the same hidden width, Cycle256 has twice as many projection
weights as Cycle. At width 1,024 it has exactly as many as Butterfly.
Use the [F167](../00167-channel-budget/README.md) narrower Dense
fits as practical controls.

Layer256 uses exactly the same initial weights and parameter count
as Cycle256. It changes the pairing bit once per layer. Cycle256
changes it after each of the four maps in a layer. Bits wrap after
three positions at 1,024 and four at 2,048. The kernels and packed
shapes match. Both put results back in canonical order after every
map. This isolates how often partners change without giving either
reader a special fused implementation.

## Paired scores

All models have four layers and ordinary 512-byte causal attention.
Seeds 1461 / 1462 use the same F166 schedule and 40.96 million
targets per fit. Compare time only within the fitting group, 1,024
on the 3090 and 2,048 on the 4090. Earlier controls were measured
separately on the same GPU.

| Group | Reader | Parameters | Bits/byte | Accuracy % | Seconds |
|---:|---|---:|---:|---:|---:|
| 1024 | Dense | 50,612,224 | 0.80840 / 0.80736 | 82.10 / 82.12 | 449.3 / 449.5 |
| 1024 | Cycle | 6,572,032 | 0.92270 / 0.89899 | 79.74 / 80.27 | 230.9 / 233.4 |
| 1024 | Butterfly | 12,863,488 | 0.91245 / 0.91288 | 79.93 / 79.96 | 352.2 / 352.3 |
| 1024 | Cycle256 | 12,863,488 | 0.84108 / 0.88125 | 81.40 / 80.58 | 249.3 / 251.1 |
| 1024 | Layer256 | 12,863,488 | 0.88820 / 0.83140 | 80.46 / 81.64 | 248.5 / 249.0 |
| 1024 | Dense512 | 12,723,200 | 0.85575 / 0.85846 | 81.11 / 81.07 | 159.7 / 160.0 |
| 2048 | Dense | 201,887,744 | 0.77571 / 0.77880 | 82.73 / 82.66 | 742.8 / 744.0 |
| 2048 | Cycle | 13,144,064 | 0.91881 / 0.91857 | 79.82 / 79.77 | 190.6 / 191.2 |
| 2048 | Butterfly | 29,921,280 | 0.85759 / 0.86767 | 81.00 / 80.83 | 310.6 / 311.0 |
| 2048 | Cycle256 | 25,726,976 | 0.82989 / 0.82967 | 81.65 / 81.66 | 226.2 / 226.8 |
| 2048 | Layer256 | 25,726,976 | 0.86030 / 0.85808 | 81.02 / 81.02 | 225.4 / 225.3 |
| 2048 | Dense768 | 28,521,984 | 0.82227 / 0.82486 | 81.81 / 81.77 | 134.5 / 135.0 |

## Did widening the group recover half the gap?

Subtract same-width Dense loss from Cycle loss for each gap. Divide
the reduction by the original gap. For the separate layer test,
subtract Cycle256 from Layer256. Require at least a 0.01 improvement
on each start. Speed divides Dense training time by Cycle256 time.
The 1,024 group is primary. The larger width is a secondary check.

| Width | Seed | Original gap | Wider group gap | Recovered | Layer − Cycle256 | Speed |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 1461 | 0.11430 | 0.03268 | 71.4% | +0.04712 | 1.80× |
| 1024 | 1462 | 0.09162 | 0.07388 | 19.4% | -0.04985 | 1.79× |
| 2048 | 1461 | 0.14310 | 0.05418 | 62.1% | +0.03042 | 3.28× |
| 2048 | 1462 | 0.13977 | 0.05087 | 63.6% | +0.02841 | 3.28× |

The first start at 1,024 cleared the separate +0.05 Dense tolerance.
The second missed it. At 2,048, even the two similar Cycle256 runs
missed by 0.00418 and 0.00087 bits per byte beyond the tolerance.
This was a promising secondary result, with two starts and no
independent replication yet.

**At equal parameter count, prefer more neighbors per stage here.**
At 1,024, Cycle256 had the same 12,863,488 parameters as Butterfly.
It improved loss by 0.071 and 0.032 and took about 250 seconds
against 352. This changes the number and arrangement of stages.
Only the Cycle256 versus Layer256 comparison isolates when the
pairing changes. Their opposite results at 1,024 make selecting
the better schedule after seeing each seed misleading.

When width can change, the compact controls remain competitive.
At 1,024 the compact Dense 512 took 160 seconds and landed between
the two Cycle256 scores. On the 4090, Dense 768 used about 11% more
weights than Cycle256 but finished in 135 seconds and led by
0.005–0.008 bits per byte. Dense 1,024 at 204 seconds also beat
Cycle256 with more parameters. [F167](../00167-channel-budget/README.md)
has the same schedules and timings.

## Verification and scope

Used the original F166 optimizer, byte rows, learning-rate vector,
evaluation schedule and training timer. Both starts used matching
weights across schedules with order reversed on the second start.
The direct reference checked every bundle path, gradients in smaller
fixtures and sensitivity to wrong pairings. All scheduled native
checks passed including changed examples, zero-rate control and
causality. The maximum disagreement after reloading was 4.44e-14 in
short FP64 logits and 7.15e-08 bits per byte on independently
rescored open data. Earlier curve points use recorded measurements.

Both models have linear projection work in D at fixed depth and group
width. Full reach for arbitrarily large widths requires additional
stages. Full attention is still quadratic in context length. The
two-start result is specific to 20k updates, a byte vocabulary and
the shared learning-rate schedule. Changing local width also changes
the number of parameters. Use the identical-start schedule contrast
to isolate the effect of pairing frequency.

## Reproduce

Use F165–F167 artifacts and the F146 corpus with the original cards.
Use a fresh output directory and inspect [the gates](../tasks/00157-channel-groups.json)
after setup.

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

See the [trainer](../dev/channel_groups.py), [direct computation](../dev/channel_group_reference.py),
[verification](../dev/check_channel_groups.py) and [viewer](../dev/show_channel_groups.py).
