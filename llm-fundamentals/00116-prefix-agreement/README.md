# F00116 · Can two parts of the passage agree on when to commit?

**Complete · 28 December 2026** · Source `exp/00116` (`7b7ae744`) · [Plan](../tasks/00104-prefix-agreement.md) · [Decision](../dev/prefix_agreement.py) · [Reproduce](Makefile)

**Agreement cleared the loss and work tests in both training orders.**
Use two predictors until the winner on the first 32 targets also leads
by eight bits on the continuation. This kept both active for just
22.06 and 21.01 of the next 96 targets on new passages. The largest
increase over predicting with both throughout was 0.00395 and 0.00458
bits per character. Waiting a similar time on a fixed or random
schedule cost at least 0.05654 on the worst probe.

The cached CPU implementation used **43.86% less elapsed time** in
both orders on a smaller timing sample. A repeat saved 42.60% and
43.81%. All four cleared the preselected 10% threshold.

[Inspect the release decisions and CPU timings](/home/user/data/research/llm-fundamentals/exp_00116/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00116/summary.json) · [Evidence](/home/user/data/research/llm-fundamentals/exp_00116/)

## Why keep the earlier decision?

[F114](../00114-early-commitment/README.md) dropped a predictor as
soon as its rival took an eight-bit lead on the continuation. This
protected speed but hurt old stories with i and o exchanged. Most of
the costly choices contradicted the 32 targets seen earlier.

**Agree** records which predictor won those first 32 targets. It
still begins the next 96 targets with equal weight on each. Use
[F112 Adaptive](../00112-guarded-access/README.md) to combine their
probabilities and update their weights after each observed character.
At the first eight-bit lead within the suffix, drop the trailer
**only if the leader also won the prefix**. Otherwise keep going with
both. A later eight-bit lead favoring the prefix winner can still
trigger release. The crossing target always uses both. After release
the survivor predicts the rest alone.

The primary comparison uses [F111 Most](../00111-one-learner/README.md)
at 65,536 H exposures, seed 2701. Keep the four originals intact.
Table 25 offers two or four on each passage. Choose the best by prefix
loss. The other predictor is the updated copy chosen by the largest
update count on the first 64 H exposures. Ties favor the original.
SG learned Shakespeare before GPT-4 stories, GS in reverse. H consists
of GPT-3.5 stories. Neither source nor spelling labels enter the decision.

## Evidence versus waiting

**Odds** is F114’s immediate choice. **Clock** commits to the suffix
leader after a fixed duration. **Hold** uses Odds except on a random
subset where it retains both throughout. Set Clock’s duration and
Hold’s probability from F112 development, matching Agree’s expected mean
duration there up to rounding. In SG and GS the clocks were 23 and
22 targets. Hold kept both throughout by random assignment on an
expected 8.99% and 8.31% respectively.

**Plain** uses the prefix alone. **Guard** requires the copy to
beat the best eligible original by more than two bits on that prefix.
**Original** keeps the eligible original. **Current** selects among
the four updated F109 Table predictors.

On each set and order, require an H gain of at least 0.03 over
Original, H within +0.03 of Current, each old loss within +0.03 of
Original, each probe within +0.01 of Adaptive and at most 48 dual
targets on average. The table uses the new F116 sample. H gain is
Original minus the rule. The last two columns give the largest loss
increase over Original on old skills and over Adaptive on any skill.

| Order | Rule | Dual targets | H loss | H gain | Worst old | Worst vs Adaptive |
|---|---|---:|---:|---:|---:|---:|
| SG | Original | 0 | 2.11972 | 0 | 0 | +0.54146 |
| SG | Current | 0 | 1.66148 | 0.45824 | +0.67029 | +0.66231 |
| SG | Plain | 0 | 1.59524 | 0.52448 | +0.04575 | +0.05760 |
| SG | Guard | 0 | 1.61153 | 0.50819 | +0.03199 | +0.07567 |
| SG | Adaptive | 96 | 1.57826 | 0.54146 | +0.01042 | 0 |
| SG | Odds | 15.18 | 1.58223 | 0.53749 | +0.07041 | +0.06242 |
| SG | **Agree** | **22.06** | **1.57877** | **0.54096** | **+0.01161** | **+0.00395** |
| SG | Clock | 23.00 | 1.59177 | 0.52795 | +0.07008 | +0.06209 |
| SG | Hold | 22.63 | 1.58172 | 0.53800 | +0.06453 | +0.05654 |
| GS | Original | 0 | 2.11171 | 0 | 0 | +0.54883 |
| GS | Current | 0 | 1.63890 | 0.47281 | +0.81433 | +0.80425 |
| GS | Plain | 0 | 1.58376 | 0.52795 | +0.04414 | +0.04750 |
| GS | Guard | 0 | 1.60094 | 0.51077 | +0.02977 | +0.07057 |
| GS | Adaptive | 96 | 1.56288 | 0.54883 | +0.01042 | 0 |
| GS | Odds | 14.64 | 1.56848 | 0.54323 | +0.09065 | +0.08057 |
| GS | **Agree** | **21.01** | **1.56307** | **0.54864** | **+0.01311** | **+0.00458** |
| GS | Clock | 22.00 | 1.57934 | 0.53237 | +0.07322 | +0.06314 |
| GS | Hold | 21.08 | 1.56801 | 0.54370 | +0.08360 | +0.07352 |

All four schedule comparisons were within one target of Agree’s mean,
inside the planned two-target tolerance. Agree had smaller maximum
excess loss in every comparison. H loss was 0.08272 and 0.07584 below
Current. Across all skills Agree used about seven extra dual targets
relative to Odds. On G i/o the change saved 0.05880 and 0.07754.

## Which skills still need two predictors?

Each row covers 1,024 presentations. S and G are Shakespeare and GPT-4
stories. S i/o and G i/o exchange those letters on the same base texts.
Positions count all neural forecasts including prefix selection with
state reuse. Saved is the reduction from full Adaptive. Intervals are
exploratory 95% paired percentiles for Agree minus Adaptive.

| Order | Probe | Dual | Positions | Saved | vs Original | vs Adaptive | 95% interval |
|---|---|---:|---:|---:|---:|---:|---|
| SG | S | 21.57 | 230.13 | 24.44% | +0.01034 | +0.00286 | [+0.00108, +0.00511] |
| SG | S i/o | 6.85 | 212.17 | 29.59% | +0.01040 | −0.00002 | [−0.00002, −0.00002] |
| SG | G | 45.01 | 252.63 | 16.79% | −0.28212 | +0.00395 | [+0.00258, +0.00552] |
| SG | G i/o | 14.65 | 227.21 | 26.36% | +0.01161 | +0.00362 | [+0.00113, +0.00686] |
| SG | H | 22.21 | 229.33 | 24.34% | −0.54096 | +0.00050 | [+0.00006, +0.00112] |
| GS | S | 19.80 | 224.49 | 25.34% | +0.01109 | +0.00337 | [+0.00105, +0.00638] |
| GS | S i/o | 6.65 | 214.84 | 29.37% | +0.01040 | −0.00002 | [−0.00002, −0.00002] |
| GS | G | 42.65 | 252.96 | 17.42% | −0.28963 | +0.00458 | [+0.00256, +0.00700] |
| GS | G i/o | 14.00 | 224.37 | 26.77% | +0.01311 | +0.00303 | [+0.00009, +0.00746] |
| GS | H | 21.96 | 230.71 | 24.29% | −0.54864 | +0.00018 | [−0.00003, +0.00054] |

Ordinary G required the longest joint prediction and had the largest
loss penalty against Adaptive. On 250 and 244 G passages there was no
release before the end. On exchanged Shakespeare this happened once
per order. Both ends of those narrow intervals coincide at five decimals.

## When both signals were wrong

Of 5,120 presentations, 4,490 and 4,518 released one predictor at
the first eight-bit lead. Another 221 and 212 did so after an initial
disagreement. In 152 and 138 early decisions the dropped predictor
would have won the remainder.

The largest old loss increase was on G i/o. On that probe the prefix
and initial suffix lead jointly chose the updated copy seven times
in SG and four in GS. **All eleven choices lost on the remaining
characters.** Those decisions contributed 0.00319 and 0.00300 bits
per character to the total penalties of 0.00362 and 0.00303 against
Adaptive. Later commitments that lost contributed only 0.00003 and
zero. So the residual penalty here came mostly from early agreement
on the wrong survivor.

This is an empirical safeguard. Adaptive assigns at least half the
whole-suffix probability of either expert. Once a predictor stops,
Agree forfeits that one-bit guarantee.

## Transfer beyond the new passages

Largest per-probe excess over Adaptive. F112 development includes two
shorter End probes. F114 and the earlier F112 sets helped motivate
this test. Only the F116 confirmation sample was new.

| Copy | Order | F112 development | F112 confirmation | F114 confirmation | F116 confirmation |
|---|---|---:|---:|---:|---:|
| Most | SG | +0.00668 | +0.00477 | +0.00519 | +0.00395 |
| Most | GS | +0.00908 | +0.00454 | +0.00721 | +0.00458 |
| Least | SG | +0.00528 | +0.00507 | +0.00444 | +0.00534 |
| Least | GS | +0.00795 | +0.00435 | +0.00639 | +0.00508 |

Agree also cleared every gate for Least, the copy of the least
practiced child. Most and Least trade places on H across orders.
The useful decision here is how to combine evidence about access.
These comparisons provide no consistent advantage for choosing
the busiest child.

## Does the cached implementation really save time?

Use a single passage at a time and keep each candidate’s key and value
states for all three attention layers. Process the 32 known prefix
targets together for each candidate. Reuse the two surviving states
to predict one character at a time. After release the dropped predictor
receives no more input. Both policies pay for Table lookup, prefix
processing and all predictions through the last target.

| Neural positions per excerpt | Adaptive SG / GS | Agree SG / GS | Saved SG / GS |
|---|---:|---:|---:|
| Reuse both prefixes | 304.24 / 304.46 | 230.30 / 229.47 | 24.30% / 24.63% |
| Re-read both prefixes once | 368.24 / 368.46 | 294.30 / 293.47 | 20.08% / 20.35% |
| Recompute context every step | 15,568.24 / 15,568.46 | 9,150.13 / 9,074.30 | 41.23% / 41.71% |

The first row counts 32(k + 1) for k eligible originals plus the
updated copy, then 96 plus the dual duration. The other rows use
[F114’s alternate conventions](../00114-early-commitment/README.md#forecast-work).
All policies that can release a predictor still need five sets of
weights available. Each active key and value cache reserves 0.75 MiB
in double precision for the full context.

The [CPU implementation](../dev/agreement_stream.py) uses the first
convention. We timed 16 preselected passages per probe, with shared
positions across spelling pairs, on one AMD EPYC 7702P thread. Times
are milliseconds per passage averaged over four paired rounds with
alternating execution order. The models were warm. Timing excludes
loading the data and weights.

| Probe | SG Adaptive | SG Agree | Saved | GS Adaptive | GS Agree | Saved |
|---|---:|---:|---:|---:|---:|---:|
| S | 188.42 | 114.07 | 39.46% | 179.11 | 100.31 | 44.00% |
| S i/o | 183.21 | 88.36 | 51.77% | 178.76 | 86.12 | 51.82% |
| G | 185.10 | 121.60 | 34.31% | 182.55 | 125.31 | 31.36% |
| G i/o | 187.69 | 93.32 | 50.28% | 182.38 | 93.36 | 48.81% |
| H | 182.99 | 103.32 | 43.54% | 183.93 | 103.96 | 43.48% |
| All | 185.48 | 104.13 | 43.86% | 181.35 | 101.81 | 43.86% |

The [first run](/home/user/data/research/llm-fundamentals/exp_00116/stream.json)
saved 43.24% to 44.20% across individual rounds. In the
[repeat](/home/user/data/research/llm-fundamentals/exp_00116/repeat-stream.json)
the range was 42.43% to 43.90%. The timing sample used both predictors
for 21.125 and 19.8 continuation targets on average.

Time fell more than the count of cached positions. The 32 prefix
positions run together in a single pass per predictor. Incremental
suffix forecasts require separate calls, and release also eliminates
the remaining two-model probability calculations. The timing sample
is smaller than the loss sample. These times apply to this CPU
implementation and batch size. Larger batches and other devices could
change the tradeoff.

## Inputs, checks and limits

- The [sampler](../dev/agreement_text.py) used Gutenberg 100 and
  TinyStories data08 with seed 2949. It rejected shared 48-character
  windows against F112 and F114 and their earlier training and probe
  history, within passages and between new passages. History or
  earlier selections eliminated 710 S, 54 G and 205 H candidates.
  Rejecting shared windows between paired renderings eliminated a
  further 15 S and 21 G. Full story texts are distinct across the
  three confirmation samples. There are 3,072 new base passages.
- Paired intervals use 4,000 resamples within each probe, seed 2951,
  shared across rules, arms, orders and spelling pairs. They apply to
  passage variation for one training seed. There is no adjustment for
  multiple probes. The benchmark sample used seed 2952.
- [Frozen forecasts](../dev/agreement_forecasts.py) used CPU double
  precision on the new passages. Every method within each probe set
  uses identical forecasts. There was no training, threshold search
  or closed exam.
- [Independent verification](../dev/verify_agreement.py) reconstructed
  inputs, all selectors, path probabilities, release decisions,
  reversals, costs, intervals and gates. It checked 230,400 sampled
  new forecasts and all 30,720 distinct streamed target losses against
  the full causal replay. The initial timing audit treated per-round
  records as numbers. We corrected the comparison to check each
  field and added a regression test. Both audits then passed on the
  unchanged outputs. All 13 [tests](../dev/test_prefix_agreement.py)
  passed. [Audit log](/home/user/data/research/llm-fundamentals/exp_00116/audit.log).
- [Reproduction](/home/user/data/research/llm-fundamentals/exp_00116/compare.log)
  from independent F109 and F111 training repeats matched inputs,
  forecasts, streamed losses, choices, scores and costs exactly.
  The viewer differed only in measured times. Browser tests exercised
  408 selections at each of ten widths. [Source hashes](/home/user/data/research/llm-fundamentals/exp_00116/source.sha256).

**Next test.** Check the same rule on independently trained weights
from another seed. Repeating deterministic training checks the code
but does not tell us how often two independently learned predictors
make the same early mistake.

From this experiment directory, use the earlier input archives and
a fresh output directory. To reproduce the independent comparison,
repeat with `BASE` and `SINGLE` set to the reproduced F109 and F111
directories. Run the two timing measurements separately.

```sh
export OUT="$(mktemp -d)"
make -j2 run
make score stream verify page
make test
make compare REPEAT=/path/to/repeat
```
