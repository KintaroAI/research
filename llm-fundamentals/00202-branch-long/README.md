# F202 · Can fast training preserve specific distant details?

**Negative on recall** · [Plan](../tasks/00190-branch-long.md)
· [Runner](../dev/branch_long.py) · [Kernels](../dev/branch_tree.py)
· [Tests](../dev/test_branch_long.py) · Source `ab8741db` · `exp/00202`
· [Verified comparisons](/home/user/data/research/llm-fundamentals/exp_00202/001_long/verified.json)

**Key trained at 1.68× and 1.71× Dense speed. It scored
0.70393 and 0.70104 bits per byte against Dense at 0.76491 and 0.75649.
It remembered just 13 and 14 of 128 name pairs against
97 and 95 for Dense.** Average prediction quality and access
to a specific earlier detail gave different answers.

## Same learner, different access to the past

Each four-layer Transformer has width 256 and 3,215,872 parameters.
Train each for 100,000 AdamW updates of two 8,192-byte TinyStories
streams. Each fit sees the same 1,638,400,000 training targets.
Order matches within each start and differs between starts. The schedule, initialization within each seed,
query and key normalization, BF16 Flash training and deterministic
settings match. Continue every [F201](../00201-branch-pilot/README.md)
pilot on the RTX 4090. Start the second set from scratch on a 3090.
Only compare speeds within each seed and device.

* Dense attends to the entire prefix.
* Each hierarchy keeps the current causal 128-byte block and one
  preceding block. Successively older intervals span one, two, four
  and more blocks up to the beginning. Tree stores one mean K/V
  per interval. Tree2 splits that interval into two equal lengths.
* TreeRandom keeps one raw K/V at a fixed random position per
  interval and head, plus the mean of the others. Key instead
  picks the most unusual key by squared distance from the mean
  within a block. At each merge only the two winners compete
  against the larger interval mean. A winner at one layer need
  not win at another.
* Empty entries vote as zero keys and values. Erasure zeros the
  remote entries while keeping the slot count. All entries have
  unit weight. A summary has no extra vote for its length.

Fixed width, 128-byte blocks and logarithmically many intervals
give O(n log n) selection and attention work, including the
winner tournament. Dense attention is quadratic in sequence length.
The width projections and vocabulary are unchanged. See [F199](../00199-branch-replay/README.md)
for matched timings at 2K, 8K and 32K. Only 8K received full training.

## Ordinary prediction

Evaluate 1,024 report rows, 8,388,608 next bytes. Edge covers the
first 16 bytes of each block. Lower loss is better. Time includes
the pilot when present, input gather, clipping and optimizer in
synchronized update windows. Setup, checkpointing and evaluations
are excluded. Peak measures allocated MiB in the final fitting segment,
including resident data, setup and validation. It cannot establish
peak memory savings for the whole pipeline.

| Seed | Reader | Bits/byte | Edge | Accuracy | Erased bits/byte | Seconds | Speed | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1461 | Dense | 0.76491 | 0.77921 | 83.05% | — | 2149.7 | 1.00× | 2746 |
| 1461 | Key | 0.70393 | 0.73605 | 84.37% | 0.70553 | 1279.4 | 1.68× | 2761 |
| 1461 | TreeRandom | 0.70441 | 0.73527 | 84.36% | 0.70525 | 1273.5 | 1.69× | 2761 |
| 1461 | Tree | 0.70687 | 0.73759 | 84.32% | 0.70726 | 1231.1 | 1.75× | 2731 |
| 1461 | Tree2 | 0.70996 | 0.74074 | 84.25% | 0.78180 | 1246.3 | 1.72× | 2760 |
| 1462 | Dense | 0.75649 | 0.77013 | 83.23% | — | 4422.0 | 1.00× | 2666 |
| 1462 | Key | 0.70104 | 0.73265 | 84.42% | 0.70263 | 2588.7 | 1.71× | 2761 |
| 1462 | TreeRandom | 0.69846 | 0.72920 | 84.49% | 0.69832 | 2579.5 | 1.71× | 2761 |
| 1462 | Tree2 | 0.70407 | 0.73491 | 84.37% | 1.21171 | 2534.4 | 1.74× | 2760 |

## Can changing a name change the answer?

Use the unchanged [F195](../00195-tree-recall/README.md) 128
stories with 256–511 intervening bytes. For each story replace
the first name with a second plausible name. Require both versions
to favor their own spelling over the alternative. Score complete
candidate names from the preceding logits in FP32. Accuracy counts
the two prompts separately. Median is the signed log odds change in
bits averaged over the two prompts per story. The last column
compares paired wins with and without the remote entries, in
percentage points with paired 95% intervals from 5,000 story draws.

| Seed | Reader | Both /128 | Accuracy | Median | Both erased | Gain over erasure [95%] |
|---|---|---:|---:|---:|---:|---:|
| 1461 | Dense | 97 | 87.89% | 8.400 | — | — |
| 1461 | Key | 13 | 55.08% | 0.090 | 0 | +10.2 [+5.5, +15.6] |
| 1461 | TreeRandom | 4 | 51.56% | 0.570 | 5 | -0.8 [-2.3, +0.0] |
| 1461 | Tree | 5 | 51.95% | 0.719 | 5 | +0.0 [+0.0, +0.0] |
| 1461 | Tree2 | 7 | 52.73% | 0.584 | 6 | +0.8 [+0.0, +2.3] |
| 1462 | Dense | 95 | 87.11% | 8.215 | — | — |
| 1462 | Key | 14 | 55.47% | 0.606 | 4 | +7.8 [+3.1, +12.5] |
| 1462 | TreeRandom | 4 | 51.56% | 0.037 | 4 | +0.0 [+0.0, +0.0] |
| 1462 | Tree2 | 7 | 52.73% | 0.152 | 6 | +0.8 [-1.6, +3.9] |

Both Dense controls qualified with at least 80 pairs. Key needed
80% of the corresponding Dense count, positive median influence,
a positive lower confidence bound against erasure, loss at least
as good as Dense and at least 1.25× throughput on each start.
Failure on paired recall rules it out even if other conditions
pass. The name stories are shorter than 2K, repeated open probes,
and ranking two supplied names is easier than free generation.

**Does choosing an unusual key help?** TreeRandom scored
4 and 4 pairs. Key minus TreeRandom by seed

* 1461 · +7.0 [+2.3, +11.7] percentage points.
* 1462 · +7.8 [+2.3, +13.3] percentage points.

Both lower bounds clear zero. Selection improved recall over
a random survivor. The two choices had similar training times
and swapped order on ordinary loss between starts.

Tree2 was sensitive to erasure on ordinary text, especially on
the second start. Removing its two means raised loss by 0.07184
and 0.50764 bits per byte. Its seven paired wins fell to six on
both starts. This intervention measures dependence on the remote
slots. It does not show which details they carry or control for
the distribution change from putting zeros in occupied slots.
A useful follow-up would exchange summaries between stories at
matched positions while keeping the slot count and scale.

Our next comparison [F214](../00214-bridge-long/README.md) extends
one exact layer while retaining the same three lower hierarchies.
[F219](../00219-native-retry/README.md) asks whether adding a
few full reads at inference can recover missing details.

## Verification and reproduction

Fit order on 1461 was Key, Dense, TreeRandom, Tree, Tree2.
On 1462 it was Dense, Key, TreeRandom, Tree2. We skipped the optional
one-mean Tree at 1462 based on the time budget. Its projected
2,494 training seconds exceeded the 1,423 seconds left for fitting
and checks. All required arms completed.
Check source and input hashes, restoration including Adam moments,
causality, initial parameters and the 10k bigram gate.
Verify each completed checkpoint independently with FP64 probability
normalization, then check saved score hashes at aggregation. Three
dedicated tests and the shared suite passed. Closed exam sealed.

From this directory with the archived dependencies, F146 cache
and the two cards in PCI order, use a fresh output directory.
Check all setup observations against the [registered thresholds](../tasks/00190-branch-long.json)
before fitting. Stop if any miss. The seed loops can run in parallel
after admission.

```sh
export OUT=$(mktemp -d) CACHE=/tmp/tinystories-f146
make test
for seed in 1461 1462; do make device SEED="$seed"; done
make preflight
```

After admission, in the same shell, run

```sh
for seed in 1461 1462; do
  arms="Key Dense TreeRandom Tree Tree2"
  if [ "$seed" = 1462 ]; then arms="Dense Key TreeRandom Tree2"; fi
  for arm in $arms; do
    make fit evaluate verify SEED="$seed" ARM="$arm"
  done
done
make summarize
```
