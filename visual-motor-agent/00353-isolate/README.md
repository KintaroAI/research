# vm-00353 · Distance from familiar keys lets motion through

**Complete · 2026-12-22.** Source `exp/vm-00353` · [Plan](../tasks/00368-isolate.md) · [Release](../dev/isolate_route.py) · [Training](../dev/cede_train.py) · [Scoring](../dev/cede_eval.py) · [Audit](../dev/isolate_check.py) · [Makefile](Makefile)

**The new exception opened a slot for Breakout at tick 75.** Paddle accuracy reached 71.09% by 6k, up from 4.59% with the strict rule. All seven late readings passed the paddle and old-skill floors. Ball prediction still failed.

[Watch the two decisions and Breakout forecasts](/home/user/data/research/visual-motor-agent/exp_00353/videos/forecast.mp4) · [Detailed results](/home/user/data/research/visual-motor-agent/exp_00353/summary.json)

![Two motion decisions and the effect of the new rule on forecasts](images/accuracy.png)

## The extra way to qualify

We repeated [vm-00352](../00352-motiongate/README.md) from the same vm-00332 state on the original Breakout arrival. The strict consistency requirement had refused every block. Each block contains 32 consecutive high-error rejections. Its agreement is the length of the mean of those unit signatures. The usual threshold is the corresponding length for the high-error key closest to the last request.

We kept that test. A block can now also qualify when its agreement reaches 0.50, its highest cosine with any occupied key is below 0.50 and its agreement is at least twice that cosine. Even low-error keys count for this comparison. We chose these conditions after inspecting these recordings.

| Ticks | Agreement | Strict cutoff | Nearest cosine | Twice cosine | Decision |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12–43 | 0.61956 | 0.97888 | 0.35182 | 0.70365 | Wait |
| 44–75 | 0.91338 | 0.97888 | 0.36053 | 0.72105 | Release |

The first block included 20 windows spanning the switch. Only the second was entirely Breakout. Its agreement cleared twice the nearest cosine. The router combined A and Discs under the frozen base, released their shared private slot and initialized its weights and AdamW state from the base. The last observation seeded the new key. The D and E slots remained available.

[Immediate release](../00337-relative/README.md) had started at tick 43. The existing rule for admitting individual observations to a specialist stayed the same. Only the decision to release the slot changed. There were no switch labels, replay or changes to vision or shared matrices.

## Open motion forecasts

Paddle accuracy is the percentage of 1,024 cases located within two pixels at +8. Ball hits use the same tolerance in 1,005 eligible cases. The last two columns describe the new run. Strict stopped at 6k.

| Tick | Immediate paddle | Strict paddle | New paddle | Ball hits | Retained steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 4.59 | 4.59 | 4.59 | 0 | 0 |
| 500 | 34.67 | 4.59 | 33.30 | 0 | 384 |
| 3,000 | 75.39 | 4.59 | 75.20 | 0 | 2,880 |
| 6,000 | 71.09 | 4.59 | 71.09 | 0 | 5,888 |
| 12,000 | 79.00 | — | 79.00 | 0 | 11,872 |
| 24,000 | 72.85 | — | 72.85 | 0 | 23,872 |
| 28,000 | 74.80 | — | 74.80 | 0 | 27,872 |
| 32,000 | 72.36 | — | 72.36 | 1 | 31,872 |
| 36,000 | 80.08 | — | 79.98 | 0 | 35,872 |
| 40,000 | 79.10 | — | 79.20 | 0 | 39,872 |
| 44,000 | 70.90 | — | 70.70 | 1 | 43,872 |
| 48,000 | 73.44 | — | 73.34 | 0 | 47,872 |

At 500 ticks, delaying release cost 14 correct paddle locations. Immediate and the new rule both got 728 paddles right at 6k. The worst late score was 70.70% here and 70.90% with immediate release. The reader chose the first slot on all 1,024 court histories at every reading. Its function changed when that slot was reclaimed.

Copying the last observation got 273 paddles and six balls right. The new policy correctly located at most one ball at any reading. It failed the required two-point gain over both opening and copying.

| Prior skills (%) | A+D | D | E | Food | Poison |
| --- | ---: | ---: | ---: | ---: | ---: |
| Opening | 86.28 | 89.42 | 88.43 | 57.76 | 63.23 |
| Strict at 6k | 86.28 | 89.42 | 89.29 | 57.76 | 63.23 |
| New at 6k | 86.19 | 89.42 | 89.29 | 55.91 | 61.62 |
| New at 48k | 86.19 | 89.42 | 89.29 | 55.91 | 61.62 |

The old skills met their four floors at every late reading. Eleven provisional E weight updates on mixed histories rolled back. Those signatures remained in its routing key, increasing the count from 11,809 to 11,820. Breakout received 47,926 updates, including 6,002 accepted by the earlier relative match rule. Of those 47,926 updates, 47,872 were retained and 54 were provisional at the end. Using the base to answer A and Discs also means they cannot keep learning.

## Earlier letter decisions

We rechecked every opportunity through first acceptance on the [short](../00348-cohere/README.md) and [long](../00350-shuffles/README.md) shuffled arrivals and the clean arrival. These were decision checks only. The table gives the smallest maximum cosine with any occupied key on each path.

| Prelude | Blocks | Minimum nearest cosine | Release tick |
| --- | ---: | ---: | ---: |
| Short | 10 | 0.64806 | 343 |
| Long | 130 | 0.64526 | 4,183 |
| Clean | 2 | 0.77753 | 87 |

No letter block met the new exception. All three paths accepted the same F observations 56–87 under the original consistency rule. This preserves earlier decisions on familiar recordings. The shared F suffix gives only one positive example, and nearby blocks have overlapping histories. A sustained disturbance far from familiar keys remains untested.

## Verification and limits

The exception reused the same 16,384-byte temporary sum plus counters. Three private vectors, their AdamW moments and four key sums still occupy 634,624 bytes. This excludes working state and the frozen base checkpoint used on release.

The audit checked the two motion decisions, prior comparisons, optimizer reset, first 1,000 training ticks, saved states and forecast scores. All 336 tests passed. The closed exam stayed sealed. This is a repair on one known motion sequence, with no return to the older worlds during training.

From this directory with the project environments and archives vm-00222, vm-00241, vm-00290, vm-00300, vm-00318, vm-00319, vm-00320, vm-00327, vm-00332, vm-00336, vm-00337, vm-00339, vm-00348, vm-00350 and vm-00352, run

```sh
export OUT="$(mktemp -d)"
make test run CARD=1
```

Use END=6000 in a fresh output directory to repeat the early screen.

A clean export of `exp/vm-00353` matched the source manifest and passed 336 tests. We checked the reproduction commands and regenerated the chart and video byte for byte from the audited results. This tag check used the saved measurements.

## Next

Try an unfamiliar motion disturbance before the real arrival. Count any mistaken release, then check both acquisition and return to older skills.
