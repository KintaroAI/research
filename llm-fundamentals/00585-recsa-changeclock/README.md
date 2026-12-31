# F585 · What a skipped passage saves in time

[Plan](../tasks/00573-recsa-changeclock.md) · [Checks](../tasks/00573-recsa-changeclock.json)
· [Runner](../dev/recsa_changeclock.py) · [Live computation](../dev/recsa_changeclock_path.py)
· [Anchors](../dev/recsa_changeclock_data.py) · [Tests](../dev/test_recsa_changeclock.py)
· [CPU audit](../dev/audit585.py) · Source `ae2ed8be` · Tag `exp/00585`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00585/001_changeclock/verified.json)
· [Timing observations](/home/user/data/research/llm-fundamentals/exp_00585/001_changeclock/timings.json)

**Skipping four of five remote calls saved about a tenth of
prediction time on unchanged text.** Both policies passed the
timing requirements with the memory index already built. The
learned alarm Detect cut calls from 489 to 94 and saved **10.01%**
of the total time. The simpler Peak rule kept 102 and saved
**10.57%**.

On interrupted text Detect issued 362 of 597 calls and saved
**4.37%**. Peak issued 359 and saved **5.30%**. All the actual
addresses, local scores, remote scores and final prediction
costs matched the earlier records exactly.

Three things limited the savings.

* Local prediction and copying still cost about **505 ms**
  for 64 histories, roughly 78–80% of Original's total.
* Even with similar call counts, the learned gate took about
  7 ms versus .29 ms for the single-token test. Peak finished
  faster in all eight rounds in both conditions. The median
  paired difference was 2.95 ms on Intact and 6.75 ms on
  Interrupted. Neither timing test required Peak to beat Detect.
* The main comparison assumes the index already exists. As a
  sensitivity check, add the single observed construction time
  to each policy's time in every paired round. Detect's median
  saving then falls to **3.52%** on Intact and **1.84%** on
  Interrupted. Peak saves **3.71%** and **2.24%**. This is a
  calculation from the recorded stages. The experiment did
  not time repeated cold starts.

## What runs on each window

We used 64 of [F579](../00579-recsa-permute/README.md)'s
1,536 windows, sampled without replacement with seed 5851.
Measure the same windows unchanged and after moving a passage
of 128 subwords back across 4,096 others. The passage’s continuation
appears at an unannounced time within the 512 scored positions.
Run all 16 calls or refusals per window. Include time outside
the specific 128 returning subwords used for F579's quality test.
The sample comes from previously studied open data. The closed
exam stayed sealed.

Build one index for each window with the frozen
[F534](../00534-recsa-words/README.md) locator and the
[F558](../00558-recsa-protected/README.md) fixed grid. Each
of 1,024 keys represents 48 IDs around a position among the
first 15,744. Construct the Group tree before any prediction.
Reuse the same tree across policies and rounds.

Each measured round starts with fresh local predictions. Run
the frozen F435 DenseLong reader on contexts of 32, 96 and
512 IDs before each group of 32 outcomes. Combine the three
as in F558. At each 128-ID boundary also score the preceding
32 visible tokens from 96 and 512 positions including those
tokens. Compute both sets of exact continuation votes from
512 and 16,384 positions, including the original padding.
Form Anchor from short votes and the 512-context reader.

Then each policy makes its decisions from local evidence alone.

* **Original** renews the comparison of 96 versus 512 every
  128 positions. A four-bit advantage for the long context
  vetoes retrieval.
* **Peak** and **Detect** additionally require a four-bit
  lead for adaptive local prediction over the 512-context
  reader or an alarm on recent local costs. Peak uses the
  highest single-token cost. Detect uses 102 statistics and
  the frozen fitted rule. Both thresholds come directly from
  [F582](../00582-recsa-changeprice/README.md).
* **Never** skips all retrieval. It keeps the local evidence
  and exact votes. Its timing still includes visible scoring
  and F582's no-call mixture computation. A dedicated baseline
  could omit both.

Compact admitted queries before encoding them, search within
each window, then compact all remote reader prompts. One query
uses 32 visible subwords and scores 126 vectors. The reader
receives the winning 128-subword neighborhood, 32 recent IDs
and the actual earlier outcomes. Mix the result back into
the local predictions as in F582. Skipped rows have no
address or remote reader output. Fill their unused entries
with NaN before mixing.

This is a batched offline replay. The actual earlier observations
are available under teacher forcing, so admitted calls can be
packed across decision times and windows. The causal mask and
lagged detector prevent use of future observations. This degree
of packing may be unavailable in live generation.

## Time per batch of 64 histories

One CPU thread on an AMD EPYC 7702P and one RTX 4090.
One warmup, then eight rounds rotating which policy ran first.
The GPU was checked for other compute users around every round.
Device results returned to the CPU before the clock advanced
to another stage. Host resources remained shared.

Each round measures local work once and adds that actual time
to each alternative. Extra includes gating, packing, lookup,
remote reading, combining votes and mixing forecasts. Time in
milliseconds. Total range covers all rounds. The last two
columns show ratios paired with Original in the same round.
Detect passes with median ratio at most .95 on Intact and
at most 1.02 on Interrupted. Apply both tests separately to Peak.

| Condition | Policy | Calls | Extra | Total | Total range | Ratio | Ratio range |
|---|---|---:|---:|---:|---:|---:|---:|
| Intact | Original | 489 | 130.57 | 634.68 | 631.36–708.38 | 1.0000 | 1.0000–1.0000 |
| Intact | Peak | 102 | 63.67 | 567.88 | 565.80–642.60 | 0.8943 | 0.8913–0.9071 |
| Intact | Detect | 94 | 66.45 | 571.29 | 568.68–644.64 | 0.8999 | 0.8960–0.9100 |
| Intact | Never | 0 | 21.11 | 526.10 | 523.48–600.05 | 0.8277 | 0.8237–0.8471 |
| Interrupted | Original | 597 | 145.88 | 651.31 | 649.50–655.01 | 1.0000 | 1.0000–1.0000 |
| Interrupted | Peak | 359 | 111.01 | 615.84 | 615.09–620.45 | 0.9470 | 0.9441–0.9483 |
| Interrupted | Detect | 362 | 117.77 | 623.30 | 620.50–625.82 | 0.9563 | 0.9543–0.9599 |
| Interrupted | Never | 0 | 21.19 | 526.29 | 525.28–529.35 | 0.8088 | 0.8066–0.8120 |

### Where the time went

Medians by stage can sum to a slightly different number than
the median total. Visible scores are the two 32-token checks
repeated four times per history. Votes includes forming Anchor.

| Common work, ms | Local views and mixture | Visible | Votes | Total |
|---|---:|---:|---:|---:|
| Intact | 353.98 | 59.37 | 90.34 | 504.88 |
| Interrupted | 353.41 | 59.60 | 92.07 | 505.05 |

| Additional work, ms | Policy | Gate | Query | Beam | Remote | Final mixture |
|---|---|---:|---:|---:|---:|---:|
| Intact | Original | 0.13 | 6.93 | 43.20 | 57.16 | 22.97 |
| Intact | Peak | 0.29 | 1.94 | 23.59 | 15.42 | 22.26 |
| Intact | Detect | 6.98 | 2.09 | 23.35 | 11.89 | 22.14 |
| Intact | Never | 0.01 | 0.00 | 0.00 | 0.00 | 21.10 |
| Interrupted | Original | 0.13 | 8.01 | 47.16 | 67.30 | 23.24 |
| Interrupted | Peak | 0.29 | 4.87 | 39.32 | 43.34 | 22.94 |
| Interrupted | Detect | 7.00 | 5.04 | 39.33 | 43.41 | 22.92 |
| Interrupted | Never | 0.01 | 0.00 | 0.00 | 0.00 | 21.18 |

The separate index construction runs once before warmup.
The figures include gathering and encoding all fixed keys,
transfers and building the trees. They exclude loading data
and weights, compilation and verification. Never can dispense
with the index entirely. Rebuilding an index for every window
would weigh heavily on any method that reads remote passages.

| Build for 64 histories, ms | Key encoding | Group tree | Total |
|---|---:|---:|---:|
| Intact | 433.42 | 737.87 | 1171.29 |
| Interrupted | 208.50 | 683.09 | 891.59 |

## Physical work

The local reader always computes 16 × (63 + 127 + 543)
hidden positions and 4 × (95 + 511) visible positions for
each history. That is **905,728** across 64 windows. It projects
**114,688** vocabulary distributions. Remote queries are padded
to multiples of 128 for the locator. Remote reader calls are
padded to multiples of 32. The padding uses zero IDs. Only
issued queries enter search. Each delivered remote prompt
requires 191 hidden positions and 32 output distributions.

| Condition | Policy | Issued | Encoded | Vector scores | Reader rows | Extra hidden | Extra outputs |
|---|---|---:|---:|---:|---:|---:|---:|
| Intact | Original | 489 | 512 | 61,614 | 512 | 97,792 | 16,384 |
| Intact | Peak | 102 | 128 | 12,852 | 128 | 24,448 | 4,096 |
| Intact | Detect | 94 | 128 | 11,844 | 96 | 18,336 | 3,072 |
| Intact | Never | 0 | 0 | 0 | 0 | 0 | 0 |
| Interrupted | Original | 597 | 640 | 75,222 | 608 | 116,128 | 19,456 |
| Interrupted | Peak | 359 | 384 | 45,234 | 384 | 73,344 | 12,288 |
| Interrupted | Detect | 362 | 384 | 45,612 | 384 | 73,344 | 12,288 |
| Interrupted | Never | 0 | 0 | 0 | 0 | 0 | 0 |

### Earlier attempt retained for comparison

The [initial run](/home/user/data/research/llm-fundamentals/exp_00585/first/001_changeclock/timings.json)
at `e38530cf` reproduced every forecast on the GPU and stopped in
its CPU audit. My check demanded exactly zero time in the remote
reader stage for Never. Allocating **empty** result arrays took
3.13 microseconds in the first failing row. The corrected audit
checks zero query and beam time, zero physical capacity, empty
addresses and an empty reader result. It keeps that allocation
time in the total.

Only the CPU audit changed. After requalification we repeated
the full experiment, including the timing. The tables above
refer to that repeat. The original observations below are
separate, with no pooling or choice of the faster attempt.

| First attempt, median ms | Original | Peak | Detect | Never | Peak ratio | Detect ratio |
|---|---:|---:|---:|---:|---:|---:|
| Intact | 647.93 | 579.57 | 582.33 | 536.03 | 0.8950 | 0.8990 |
| Interrupted | 665.27 | 628.65 | 636.17 | 536.76 | 0.9445 | 0.9556 |

The first attempt's separate index construction took 1,212.93 ms
for Intact and 916.00 ms for Interrupted. The Intact build always
came first and could include one-time initialization. Comparing
construction speed between the two conditions is unwarranted.

## Verification and limits

Before admission 32 sampled histories per condition reproduced
both source archives with zero price error. Later local evidence
was changed without affecting the first nine permissions. The
first eight prediction blocks precede that change and the ninth
decision still uses only those eight. Poisoned skipped slots left
all four final predictions intact. Boundary tests included no
calls, exact threshold ties and padding.

Full execution checked the index keys, local costs, copy votes,
Anchor, every issued address, 126 comparisons per lookup, every
remote cost and all 512 final costs. The tolerance was
2 × 10⁻¹¹ bits. A fresh process rebuilt the indexes, reran all
four paths and checked the frozen weights. The CPU audit checked
the archive prices, paid and useful rows, recorded output hashes
from every round, paired results and all decisions. It reused the
original timing observations. Both development suites passed.

Use the [Makefile](Makefile) with the pinned releases under
`DATA`, the same RTX 4090 and a fresh `OUT`. Run
`make test preflight`, inspect and admit, then `make run verify`.
Keep the timing device free of other work. Repeating a fixed
batch estimates variation in machine time. The repeated rounds
are not independent samples of text. This test excludes index
updates, gradient steps, interactive latency and energy.

The quality comparison stays with F582. Detect retained 82.98%
of the specific prediction benefit on the full return panel.
Peak retained 82.15%. Neither established the required 80%
lower bound. Saving time cannot resolve that uncertainty.

On different open stories, [F584](../00584-recsa-transfergate/README.md)
found both alarms cleared the quality threshold. After joining
sentences at periods [F586](../00586-recsa-period/README.md)
found Peak kept 70.41%, Detect 85.82% and a simple sum of
32 costs kept 82.31%. These timings alone cannot choose the
right alarm for that setting. Compare the simple sum against
Detect there and charge every local forecast.
