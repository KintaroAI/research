# F00140 · Can a second invitation rescue an unexpected return?

**Complete · 28 December 2026** · Source `exp/00140` (`45663319`) · [Plan](../tasks/00128-second-chance.md) · [Training and dispatch](../dev/sparse_return.py) · [Reproduce](Makefile)

**Yes, when the priority is to protect a rare skill on its
first use.** A second check brought in the quiet Transformer
on all five first Shakespeare passages missed by the first
check. Four improved. It was the only shortcut to meet every
quality and cost target. Mixed-stream CPU prediction time
fell by about half relative to always running both readers.

**A single check still had the best average loss across the
mixed stream.** The second check also called the specialist
on 2,976 ordinary stories. These calls cost more in aggregate
than the 21 late Shakespeare calls saved.

[Inspect all 768 returns](/home/user/data/research/llm-fundamentals/exp_00140/001_chance/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00140/001_chance/summary.json) · [Breakdown](/home/user/data/research/llm-fundamentals/exp_00140/details.log)

## How the second check works

[F139](../00139-sparse-return/README.md) missed two first
returns. Both became difficult in the next 32 characters.
Test that observation on [fresh passages](../dev/chance_text.py)
with the same twelve [F135](../00135-live-arrivals/README.md)
pairs. Recover both readers and their own optimizer states
after 4,124 stories. Label the reader that won more of the
last 1,024 updates busy and the other quiet.

Each pair starts eight fresh draws. In each draw, two
streams open with the same 64 stories. One continues with
stories. The other replaces one random story in each of eight
blocks of 32 with Shakespeare. The learner gets no labels or
schedule. The streams have identical training histories up to
the first replacement. No training replay. Exclude shared
48-byte spans within the new material and against the earlier
training and open probe material and both F139 streams. The
30,720 stories came from TinyStories GPT-3.5 shard 17 and the
768 returns from Gutenberg Shakespeare. The closed exam stayed sealed.

[Score targets 33–128](../dev/chance_score.py) in bits per character before learning,
using actual preceding characters. Lower is better.

- **Always** mixes both readers from equal shares and reweights
  by the probability each assigned to each observation.
- **Prefix** keeps the better reader on targets 1–32.
- **Invite** calls the quiet reader when the busy reader's
  loss on 1–32 exceeds its historical mean plus one sample
  standard deviation on those positions over the last 1,024
  F135 passages. On a call, mix until the prefix winner leads
  on the continuation by eight bits. Charge both readers for
  the crossing character. Otherwise the busy reader finishes alone.
- **Second** keeps every early call. After a skip, check loss
  on 33–64 against a separate cutoff calibrated the same way.
  If high, run the quiet reader through all 64 targets. Apply
  the same rule with the winner of 33–64 and equal shares
  starting at 65. The first 32 scored errors stand.
- **Blind** measures how much the choice of late calls matters.
  Distribute the same count uniformly among initial skips per
  fitted pair across both streams after the opening. Score
  the exact expectation offline. Durations and work can differ.
  This control uses aggregate counts and has no measured latency.

All rules share the same learning history. Both readers
predict all 128 targets for training. Only the lower-loss
reader gets an AdamW step at 0.0001 with norm clip one.
Break ties in favor of reader zero.

## What changed on the first return?

Each seed pools six related pairs. Each row had an allowed
increase of 0.03 over Always. The last four columns show
**extra** bits per character. The challenge check passed.
Using the busy reader alone cost an extra 0.62481 and
0.68166 on first returns.

| Seed | Passages per seed | Always | Prefix Δ | Invite Δ | Second Δ | Blind Δ |
|---|---|---:|---:|---:|---:|---:|
| 2702 | 48 first | 2.53872 | +0.00310 | +0.00387 | +0.00554 | +0.00415 |
| 2702 | 336 later | 2.52998 | +0.01334 | +0.01655 | +0.00429 | +0.01487 |
| 2702 | 11,904 mixed stories | 1.70366 | +0.01264 | −0.00776 | −0.00628 | −0.00656 |
| 2702 | 12,288 plain stories | 1.70385 | +0.01195 | −0.00776 | −0.00616 | −0.00654 |
| 2703 | 48 first | 2.50656 | **+0.05257** | **+0.07316** | +0.02456 | **+0.06522** |
| 2703 | 336 later | 2.52358 | +0.01385 | +0.01086 | +0.00372 | +0.00975 |
| 2703 | 11,904 mixed stories | 1.68075 | +0.01520 | −0.00753 | −0.00615 | −0.00622 |
| 2703 | 12,288 plain stories | 1.68075 | +0.01434 | −0.00746 | −0.00605 | −0.00614 |

On the 96 first returns, Second's mean loss was **2.53769**
against 2.56115 for Invite and 2.55732 for Blind. The gaps
against Always were +0.01505, +0.03852 and +0.03469 respectively.
On all 768 returns Second scored **2.53165** against 2.54307 and 2.54137.
Blind would catch 0.81 of five first skips and 3.15 of all
21 skips in expectation. Second caught all 21. All 16 later
calls improved their passage.

- All four first improvements came on 2703. In [episode 91](/home/user/data/research/llm-fundamentals/exp_00140/001_chance/comparison.html?e=91&r=1#episodes),
  the call saved 81.63 bits against Invite. Dropping any one
  fitted pair puts Second's first excess on 2703 between
  +0.02029 and +0.02947, close to the limit.
- The sole late first call on 2702, [episode 01](/home/user/data/research/llm-fundamentals/exp_00140/001_chance/comparison.html?e=01&r=1#episodes),
  cost **7.69 more bits** than continuing alone. On the last
  64 characters the busy reader beat the quiet one by 6.70 bits. Across both seeds,
  0.01333 of Second's 0.01505 first excess accumulated on
  33–64, before any late intervention could help.
- The quiet reader independently beat the busy reader on
  93/96 first continuations and 82/85 where it received no
  further updates before the first return. It won 767/768
  full Shakespeare updates and 61/23,808 ordinary updates
  in mixed streams. The
  content changes on later returns, so a lower gap alone
  cannot show that practice helped.

## Ordinary stories and cost

Of 2,997 late calls in mixed streams, 21 were Shakespeare.
The remaining 2,976 improved 45 stories and worsened 2,931.
Compared with Invite, Second saved 842 bits on Shakespeare
and lost 3,270 on stories. Mean mixed loss rose from **1.71139
to 1.71242** with 279,062 more forecasts. Always scored
1.71827. The plain stream also triggered 3,058 late calls.

On only the 23,808 identical story positions, mixed minus
plain loss was +0.000024 for Always, +0.000027 for Invite
and −0.000052 for Second. This measures a short period with
eight substitutions per episode.

Mean milliseconds per passage on an AMD EPYC 7702P with
32 concurrent workers, one pinned thread each. Time actual
cached predictions including catch-up. Rotate the four
methods over four rounds. Sample one random position per
block. Time the first replacement and matching story separately.

| Sample | Always | Prefix | Invite | Second | Repeat Always | Repeat Prefix | Repeat Invite | Repeat Second |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixed | 195.07 | 89.00 | 93.60 | 97.88 | 195.98 | 89.48 | 94.04 | 98.34 |
| Plain | 196.35 | 89.28 | 93.71 | 98.02 | 196.30 | 89.55 | 93.91 | 98.27 |
| First return | 195.13 | 88.59 | 104.24 | 105.73 | 198.42 | 89.50 | 105.75 | 107.09 |
| Matched story | 195.42 | 88.79 | 88.59 | 93.46 | 196.37 | 89.48 | 89.25 | 94.06 |

Second saved **49.82%** of mixed prediction time on both
runs. It saved 40.82% of mixed forecasts and 41.29% on
plain streams. All three shortcuts passed the 35% forecast
and 10% elapsed time requirements. Training still used both
readers for 61,440 steps per run, averaging 25.46 and 25.57 ms
per step. Both sets of weights and Adam moments still cost
13,492,224 bytes plus counters, caches and other state.

## Decision and verification

Keep Second as the reference for **first-use protection**
and Invite as the cheaper average-loss comparison. Next
test whether spending the same forecast budget earlier
works as well. Calibrate a lower first threshold using
only F135 training traces. Lock it before fresh draws.
Report actual work and time, calls on ordinary stories and
first-return loss by seed. A count-matched blind control
alone cannot answer that question. Only five first calls
changed here. Reproduction on the same data adds no seeds.

The [plan](../tasks/00128-second-chance.md) at `807afe16`
preceded implementation. Both runs used the [same runner](../dev/second_chance.py)
from `5f7996c7` for training.
Use the archived F101, F128, F133, F135 and F139 inputs.
From this directory, choose two fresh output paths and run

```sh
make run score details page verify OUT=/tmp/chance-a
make run score details page verify OUT=/tmp/chance-b
make compare OUT=/tmp/chance-a REPEAT=/tmp/chance-b
```

The [auditor](../dev/verify_second_chance.py) reconstructed
the inputs, checked opening losses in double precision,
replayed routing and checked every update recipient and
24 saved endpoints per run. On 6,912 sampled continuations,
cached decisions matched. Maximum discrepancy per target
was 0.00004077 nats, below 0.0003. The [repeat](/home/user/data/research/llm-fundamentals/exp_00140/compare.log)
matched all deterministic outputs. The 23 Python tests and
shared CUDA suites passed. The [diagnostics](../dev/chance_detail.py)
and [offline viewer](../dev/chance_page.py) separate costs
incurred before and after each call.

[First audit](/home/user/data/research/llm-fundamentals/exp_00140/full.log) · [Repeat audit](/home/user/data/research/llm-fundamentals/exp_00140/repeat-verified.log) · [Browser checks](/home/user/data/research/llm-fundamentals/exp_00140/browser.log) · [Source hashes](/home/user/data/research/llm-fundamentals/exp_00140/source.sha256) · [Result hashes](/home/user/data/research/llm-fundamentals/exp_00140/results.sha256)
