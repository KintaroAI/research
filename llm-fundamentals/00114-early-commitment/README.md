# F00114 · When can the second predictor stop?

**Complete · 28 December 2026** · Source `exp/00114` (`ca4be9dd`) · [Plan](../tasks/00102-early-commitment.md) · [Scoring](../dev/commitment_score.py) · [Reproduce](Makefile)

**An eight-bit lead was too early to commit.** Keeping just the leader
after its likelihood reached 256 times its rival’s cut estimated work
by 26.65% and 26.72% with cached prefixes. H loss stayed within
0.01 bits per character of the full two-predictor mixture. On old
stories with i and o exchanged, the penalty was **0.09441 and 0.08781**.
Both orders missed the retention test.

[Inspect costs and when each rule stops](/home/user/data/research/llm-fundamentals/exp_00114/comparison.html) · [All scores](/home/user/data/research/llm-fundamentals/exp_00114/summary.json) · [Forecasts and audits](/home/user/data/research/llm-fundamentals/exp_00114/)

## An early lead that reversed

On 1,024 new G i/o passages in SG, the updated child won the right to
answer alone 107 times. The dropped original would have predicted the
rest better **all 107 times**. In GS this happened on 102 of 104 such
decisions. The median commitment came after only 11 suffix characters
in both orders.

There was a warning before those decisions. In 102 of 107 and 95 of
102 reversals, [F112’s Plain rule](../00112-guarded-access/README.md)
would have picked the **original** from the 32 prefix targets. This
[exploratory count](/home/user/data/research/llm-fundamentals/exp_00114/diagnostic.py)
uses the existing decisions. A future test could require the prefix
and continuation to agree before dropping either predictor.

## What was available at the decision

Start from [F111 Most](../00111-one-learner/README.md) at 65,536 H
exposures. Freeze four originals plus the updated copy of the busiest
child in the first 64 updates. SG trained first on Shakespeare, then
GPT-4 TinyStories. GS reverses that earlier order. H consists of
GPT-3.5 TinyStories.

Table 25 offers two or four originals on each prefix. Keep the one
with least loss there. Pit it against the updated child. As in F112
**Adaptive**, start the next 96 targets at equal weights. After each
prediction, multiply each weight by the probability assigned to the
observed character and normalize. No prefix advantage carries into the
mixture. With both active throughout, total loss is within one bit of
the better fixed expert because the mixture assigns at least half of
either expert’s probability to the entire suffix.

**Odds** stops evaluating the trailing predictor at an eight-bit lead
in cumulative suffix loss. The crossing character still uses the
mixture. All remaining characters go to the leader. This forfeits the
one-bit guarantee. The posterior odds compare two fixed sequence
models. They do not estimate the probability of winning the rest of
a passage.

## The matched timing test

- **Reverse** drops the leader on exactly the same decisions.
- **Fixed** commits to the leader after 24 targets, one quarter of
  the suffix.
- **Clock** commits at the rounded average duration of Odds on F112
  development. That was 16 for Most in both orders.
- **Random** commits on a shuffled schedule of the same development
  durations, independent of the current excerpt. Both scheduled
  controls use only the prior development set to set their timing.
- **Plain** and **Guard** commit before the suffix. They take the copy
  if it saved more than zero or two bits respectively on the prefix.
  **Original** uses the eligible original alone. **Current** chooses
  among the four final F109 Table learners.

On each set and order, require at most 48 dual targets on average and
every probe within +0.01 of Adaptive. Also require H gain at least 0.03
over Original, H loss within +0.03 of Current and **each** old loss
within +0.03 of Original. Results below use the new confirmation set
on F111 Most. All losses are bits per character. The last two columns
are the largest changes from Original on old probes and from Adaptive
on any probe.

| Order | Rule | Dual targets | H loss | H vs Current | Worst old | Worst vs Adaptive |
|---|---|---:|---:|---:|---:|---:|
| SG | Original | 0 | 2.13370 | +0.46568 | 0 | +0.54212 |
| SG | Current | 0 | 1.66803 | 0 | +0.65890 | +0.64935 |
| SG | Plain | 0 | 1.60977 | −0.05826 | +0.04473 | +0.04582 |
| SG | Guard | 0 | 1.62368 | −0.04435 | +0.03391 | +0.06423 |
| SG | Adaptive | 96 | 1.59158 | −0.07645 | +0.01042 | 0 |
| SG | **Odds** | **14.98** | **1.60062** | **−0.06741** | **+0.10396** | **+0.09441** |
| SG | Reverse | 14.98 | 2.03864 | +0.37061 | +1.66697 | +1.65655 |
| SG | Fixed | 24 | 1.60767 | −0.06036 | +0.07241 | +0.06285 |
| SG | Clock | 16 | 1.62175 | −0.04628 | +0.11894 | +0.10938 |
| SG | Random | 16.46 | 1.64898 | −0.01905 | +0.19404 | +0.18449 |
| GS | Original | 0 | 2.11547 | +0.46643 | 0 | +0.54513 |
| GS | Current | 0 | 1.64905 | 0 | +0.79639 | +0.78659 |
| GS | Plain | 0 | 1.59151 | −0.05754 | +0.04468 | +0.04882 |
| GS | Guard | 0 | 1.60478 | −0.04426 | +0.03413 | +0.07253 |
| GS | Adaptive | 96 | 1.57034 | −0.07871 | +0.01042 | 0 |
| GS | **Odds** | **14.71** | **1.57725** | **−0.07180** | **+0.09762** | **+0.08781** |
| GS | Reverse | 14.71 | 2.02285 | +0.37381 | +1.74581 | +1.73539 |
| GS | Fixed | 24 | 1.58228 | −0.06677 | +0.06931 | +0.05950 |
| GS | Clock | 16 | 1.59716 | −0.05188 | +0.11166 | +0.10185 |
| GS | Random | 15.76 | 1.62507 | −0.02398 | +0.20661 | +0.19680 |

The separate timing test passed. Odds reduced the worst excess over
Adaptive against both Clock and Random in each order at a mean duration
within two targets of each. The extra evidence in Fixed helped more on
the worst skill at a higher cost. **No rule passed all five gates.**
Adaptive alone met all loss gates across sets and orders.

## Which passages still needed both predictors?

Each row covers 1,024 new passages. S i/o and G i/o swap the letters
on the same bases. A reversal means the dropped predictor would have
won the remaining targets. Over counts whole suffix losses more than
one bit above the better of the two experts. Intervals are paired 95%
percentiles for Odds minus Adaptive.

| Order | Probe | Dual | Reversals | Over | vs Original | vs Adaptive | 95% interval |
|---|---|---:|---:|---:|---:|---:|---|
| SG | S | 13.80 | 127 | 108 | +0.05095 | +0.04226 | [+0.03304, +0.05218] |
| SG | S i/o | 6.28 | 20 | 20 | +0.04291 | +0.03249 | [+0.01846, +0.04795] |
| SG | G | 26.84 | 147 | 78 | −0.28278 | +0.01205 | [+0.00858, +0.01619] |
| SG | G i/o | 9.81 | 116 | 110 | +0.10396 | +0.09441 | [+0.07552, +0.11438] |
| SG | H | 18.18 | 27 | 26 | −0.53309 | +0.00904 | [+0.00513, +0.01321] |
| GS | S | 13.19 | 88 | 77 | +0.04218 | +0.03297 | [+0.02492, +0.04181] |
| GS | S i/o | 6.33 | 14 | 14 | +0.03259 | +0.02218 | [+0.01085, +0.03447] |
| GS | G | 26.46 | 179 | 94 | −0.29473 | +0.01448 | [+0.01085, +0.01854] |
| GS | G i/o | 9.41 | 108 | 104 | +0.09762 | +0.08781 | [+0.07062, +0.10606] |
| GS | H | 18.15 | 20 | 15 | −0.53822 | +0.00691 | [+0.00323, +0.01111] |

Odds stopped early on 5,096 and 5,100 of 5,120 presentations.
Whole suffix losses exceeded the bound on 342 and 304. Even S i/o,
with just 20 and 14 reversals, missed the old-skill limit. On H the
point estimates are within the +0.01 margin, with both intervals
extending above it.

The failure held across both F112 sets and the new sample. It also
transferred to Least, the copy initialized from the least practiced
child. G i/o was the largest penalty against Adaptive throughout.

| Copy | Order | F112 development | F112 confirmation | New confirmation |
|---|---|---:|---:|---:|
| Most | SG | +0.07487 | +0.09726 | +0.09441 |
| Most | GS | +0.08256 | +0.08831 | +0.08781 |
| Least | SG | +0.05310 | +0.07591 | +0.07207 |
| Least | GS | +0.08344 | +0.08397 | +0.08092 |

## Forecast work

Mean neural positions per new excerpt on Most. Each pair is SG then
GS. With k eligible originals, both rules pay for 32(k + 1) prefix
positions first. If states are available, pay once for the 96 suffix
targets and once more for the d dual targets.

| Convention | Adaptive | Odds | Saved |
|---|---:|---:|---:|
| Reuse both cached prefixes | 303.99 / 304.26 | 222.97 / 222.97 | 26.65% / 26.72% |
| Read both prefixes again, then cache | 367.99 / 368.26 | 286.97 / 286.97 | 22.02% / 22.07% |
| Recompute all prior context each step | 15,567.99 / 15,568.26 | 8,547.44 / 8,531.80 | 45.10% / 45.20% |

The second row matches F112. The third sums 32+i positions for every
active model at each suffix target i starting at one. All retain five
predictors and the same table. These estimates omit state storage and
dispatch overhead. We replayed saved forecasts to isolate the decisions.
Wall-time savings under incremental inference remain unmeasured.

## Evidence and reproduction

- Seed 2701 and both training orders. The [new sample](../dev/commitment_text.py)
  uses seed 2946, Gutenberg 100 and TinyStories data07. It excludes the
  F112 sample and its complete F64–F109 input history. No shared
  48-character window within or between passages, including paired
  spellings. History or earlier selections rejected 596 S, 51 G and
  224 H candidates. The pairing check removed 11 S and 14 G. Story
  texts were distinct across the F112 and F114 selections.
- Intervals use 4,000 within-probe resamples with seed 2948 and shared
  draws across rules, orders and paired spellings. They capture passage
  variation on fixed weights. No threshold search, training or closed
  exam. These results apply to these learners and the fixed 96-target
  horizon.
- [CPU forecasts](../dev/early_commitment.py) used double precision
  for new inputs. Prior scores came from F112’s saved FP32 forecasts.
  All sampled cross-precision checks passed at absolute tolerance
  0.00005 plus relative tolerance 0.00002 in nats. The largest
  absolute difference was 0.0000891. All comparisons within a set use
  the same forecasts.
- [Independent checks](../dev/verify_commitment.py) rebuilt selections,
  computed mixture probability directly up to each stopping time, and
  matched decisions, controls, costs, intervals and gates. They also
  checked 128,000 new target forecasts including tests with truncated
  inputs. All ten [tests](../dev/test_early_commitment.py) passed.
  [Audit](/home/user/data/research/llm-fundamentals/exp_00114/audit.log) ·
  [Source hashes](/home/user/data/research/llm-fundamentals/exp_00114/source.sha256).
- The [independent repeat](/home/user/data/research/llm-fundamentals/exp_00114/compare.log)
  used the separately trained F109 and F111 reproductions. Inputs, CPU
  forecasts, choices, stopping times, scores and viewer matched byte
  for byte. The viewer passed 336 control combinations at each of ten
  widths. The [numerical audit](/home/user/data/research/llm-fundamentals/exp_00114/report-audit.log)
  checks all four tables against the saved results.

From this directory use the earlier archives with a fresh output path.

```sh
export OUT="$(mktemp -d)"
make -j2 run
make score verify page
make test
# Repeat with BASE and SINGLE set to the reproduced F109 and F111 roots.
make compare REPEAT=/path/to/repeat
```
