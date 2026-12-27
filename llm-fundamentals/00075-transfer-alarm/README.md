# F00075 · Does the detector stay quiet when stories transfer?

**Complete · Both gates failed · 2026-12-27** · [Plan](../tasks/00062-transfer-alarm.md) · [Code](../dev/transfer_alarm.py) · [Independent check](../dev/check_transfer_alarm.py) · [Makefile](Makefile)

**The detector raised an alarm on row 154 of the ordinary stories
that the existing learner handled well in F00068.**
It also detected all six vowel swaps in 48–60 excerpts. We should
use the signal to investigate a possible change and test whether the
current learner can still handle it. Allocating weights on this alarm
alone would waste capacity in some of these streams.

At 128 new excerpts all 24 cases looked right. Continuing through
6,144 revealed **eight unwanted alarms**. The detector passed 14 of
18 matched cases and 2 of 6 order changes. Both gates required every
case to pass.

[Compare two traces](/home/user/data/research/llm-fundamentals/exp_00075/comparison.html) · [Scores and decisions](/home/user/data/research/llm-fundamentals/exp_00075/summary.json) · [Full trajectories](/home/user/data/research/llm-fundamentals/exp_00075/scores.npz) · [Audit](/home/user/data/research/llm-fundamentals/exp_00075/audit.json) · [Checksums](/home/user/data/research/llm-fundamentals/exp_00075/SHA256SUMS)

## The short test hid a failure

In the viewer, open **Shuffles 2702 and 2703**, **G to H vs G to X**.
G is GPT-4 TinyStories. H is GPT-3.5 TinyStories. X presents the same H
passages with lowercase a and e exchanged, as in
[F00074](../00074-swapped-vowels/README.md).

At **new row 128**, the vowel swap had already triggered an alarm at
49. Ordinary H had six consecutive scores above its threshold. Select
**First alarm A**. The streak continued from 123 through 223, reaching
the required 32 on **154**. That left 5,990 excerpts whose routing
could have been affected. The later score reset did not retract the alarm.

[F00068](../00068-third-text/README.md) used this same H permutation.
The existing story learner received at least 99.35% of the updates in
both training orders. Its pair improved H forecasts by 0.17771–0.18880
bits per character with at most 0.00750 damage to earlier tests. A
third slot was unnecessary to pass that experiment. Here the independent
input detector had only the preceding G stream. It did not share the
neural pair's history. This comparison demonstrates a risk in treating
the alarm as an allocation rule. It cannot measure the cost or benefit
of actually opening a new branch.

## Which streams triggered?

Each entry gives the first confirmation in new excerpts, followed in
parentheses by the number still ahead. Quiet means no confirmation in
12,288 total excerpts. Both X cases required an alarm within 128 new
excerpts, with all 32 crossings after the transition. Every other case
required silence for the whole stream. No alarm came during the prefix
or from a confirming run that straddled the boundary.

| Following the prefix | Target | Document order | Seeds 2702 / 2703 | Seeds 3002 / 3003 |
| --- | --- | ---: | ---: | ---: |
| G → H | Quiet | Quiet | 154 (5,990) | Quiet |
| G → X | Detect | 60 (6,084) | 49 (6,095) | 50 (6,094) |
| H → G | Quiet | 242 (5,902) | 1,412 (4,732) | 155 (5,989) |
| G → later G | Quiet | Quiet | Quiet | Quiet |
| H → later H | Quiet | Quiet | Quiet | Quiet |
| H → later X | Detect | 54 (6,090) | 49 (6,095) | 48 (6,096) |
| G order drift | Quiet | Quiet | 153 (5,991) | 154 (5,990) |
| H order drift | Quiet | Quiet | 371 (5,773) | 368 (5,776) |

Ordinary H → G fired in every order. Silence there was a test of whether
transfer might generalize in reverse. F00068 directly established the
G → H case only. An unwanted alarm under the reverse test is a failure
of that criterion, without proof that a neural learner could safely share.

## Why did order matter?

The two fresh continuations arrived in document order after three
different permutations of the same prefix, including the original text.
By new row 64, the recent window contains only the new material. The
reference contains the same original transitions regardless of their
earlier order. **All 6,081 raw scores from new rows 64 through 6,144
matched exactly across those three streams for each source.** Their
calibrated thresholds were different.

| Later text in document order | Peak from row 64 | Ordered threshold | Original shuffle threshold | Fresh shuffle threshold |
| --- | ---: | ---: | ---: | ---: |
| G | 835.54 | 1,238.52 | 599.08 | 642.94 |
| H | 771.48 | 962.37 | 585.96 | 565.00 |

Both shuffled starts set low thresholds. The same continuing text
therefore triggered on both, even with the source unchanged. Switching
the presentation in the opposite direction, from document order to a
shuffle, stayed quiet. Every continuation with a matching presentation
order also stayed quiet.

## How much evidence was there?

Scores are weighted distribution distances. Margin means the peak score
minus the frozen threshold, so a positive margin means at least one
crossing. The first three numeric columns cover the first 128 new
excerpts. The last three show the longest false run anywhere in the
stream. For X, only pre-change scores count as false. Zero means
no false crossing.

| Case | Margin ordered | Margin 2702 | Margin 3002 | Run ordered | Run 2702 | Run 3002 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G → H | −365.96 | +63.28 | −13.05 | 15 | 101 | 8 |
| G → X | +2,296.19 | +2,715.32 | +2,634.75 | 15 | 0 | 0 |
| H → G | −19.14 | −29.58 | +27.98 | 68 | 38 | 137 |
| G → later G | −542.29 | −179.52 | −243.79 | 15 | 0 | 0 |
| H → later H | −354.03 | −229.16 | −184.50 | 0 | 0 | 0 |
| H → later X | +2,382.12 | +2,470.22 | +2,522.53 | 0 | 0 | 0 |
| G order drift | −608.40 | +97.15 | +53.29 | 15 | 165 | 137 |
| H order drift | −451.94 | +24.04 | +8.81 | 0 | 57 | 68 |

The six X cases had much larger margins than the other cases. The
artificial spelling change is conspicuous. Confidence in detecting it
does not establish that sharing a neural model harms old skills. We
did not search for another threshold.

## Design and verification

We used [F00071](../00071-persistent-change/README.md)'s **All** detector
unchanged. It compares successor distributions for 27 preceding
characters in a rolling 64-excerpt window and the disjoint older history.
The threshold is 1.5 times the highest score over rows 513–1,024.
A tie or lower score resets the run. An alarm latches on the 32nd
consecutive higher score. Only a later excerpt can use it. The detector
received no source labels or timing hints, retained no raw text and
trained no neural network.

- Each case begins with 6,144 training excerpts and continues for another
  6,144. Every excerpt has 128 transitions. The three orders share
  material. We copied the complete detector state at the end of each
  prefix for its four possible continuations.
- In each shuffled pair the first seed is for G, the second for H.
  Later same-source slices use the corresponding seed plus 10. Order
  drift switches an ordered prefix to a shuffled continuation with
  2712 or 2713 and a shuffled prefix to an ordered continuation.
- All passages came from the first 5,000 training records of data03.
  The later slices begin at G row 8,193 and H row 6,273. Equal
  128-character spans with the source's prefix caused exclusion of
  41 later H blocks and zero G blocks. We rechecked every seam.
  The original G and H inputs retained one shared span of exactly
  128 characters for compatibility with F00068. The later H versus
  later X comparison was disjoint from its prefix before exchange.
- Swapping twice restored both spelling controls exactly, including
  each row's input character. The exchange changed 129,942 of 786,432
  target characters in X and 130,258 in later X. We used no probes.
- All 19 tests passed. The full repeat matched all trajectories. A
  separate reconstruction checked normalization, overlap removal,
  ordering, spelling, entropy scores, run lengths and decisions on
  294,912 rows including repeated prefixes. Maximum absolute score
  difference was below 2.76 × 10⁻¹¹. The interactive viewer matched all
  294,912 streak counts and passed 394 UI checks plus desktop and
  mobile layout checks.

Use the F00068 and F00071 archives, original training shard and same
Python environment. Run `make test verify` from this folder to check
the archived experiment. To reproduce in a new directory, run

```sh
make run OUT=/tmp/F75-copy
make verify OUT=/tmp/F75-copy
make page OUT=/tmp/F75-copy
```
