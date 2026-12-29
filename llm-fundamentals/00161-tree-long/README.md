# F161 · Full channel mixing with compressed history on TinyStories

**Complete · 29 December 2026** · [Plan](../tasks/00149-tree-long.md) · [Compare actual stories](/home/user/data/research/llm-fundamentals/exp_00161/001_stories/tree.html) · [Audit](/home/user/data/research/llm-fundamentals/exp_00161/001_stories/verified.json)

**Tree led full attention on held-out TinyStories loss on both
8,192-byte starts.** It saved 0.05717 and 0.05059 bits per byte
and gained 1.24 and 1.09 percentage points in next-byte accuracy.
Both readers had the same 3.22 million parameters. In a separate
benchmark on one GPU, Tree processed 1.50 times as many training
targets per second at this length.

This makes Tree a promising way to train a small byte predictor.
The evidence for remembering distant details is much weaker.
Removing every pooled summary cost just 0.00034 and 0.00063 bits
per byte. Several short stories share each long context.

## Equal data

Four layers, width 256, four 64-wide heads, fixed sinusoidal positions
and 256 byte values. Both Tree and Dense have 3,215,872 trainable
parameters and start from identical weights within each seed. Dense
keeps every earlier position. Tree keeps a full previous 128-byte block,
the causal part of the current block and one pooled key and value for
each successively doubled older range. Prefix sums make the older
averages cheap. At fixed width and block size, projections cost O(T)
and the attention rectangles cost O(T log T). Cross also groups channels
in alternating pairs and has 1,643,008 parameters.

Use [F157](../00157-story-normalized-long/README.md) controls on the
same 2 × 8,192 rows with the same order per start. All use pre-pooling
query and key normalization, BF16 Flash attention, FP32 weights, clipping
at norm one, fused AdamW and CUDA graph replay. Raise learning rate to
0.0003 by 1k, hold through 70k, anneal to 0.00003. Each model sees
1,638,400,000 training targets in 100,000 updates.

Loss is bits per byte on 8,388,608 held targets. Lower is better.
Top one is exact next-byte accuracy. Block start covers the first
16 positions of each 128-byte block. Validation is a separate
524,288-target split.

| Reader | Loss | Top one | Block start | Validation |
|---|---:|---:|---:|---:|
| Dense-1461 | 0.76503 | 83.06% | 0.77900 | 0.76443 |
| Cross-1461 | 0.84947 | 81.31% | 0.88794 | 0.84945 |
| Tree-1461 | 0.70786 | 84.30% | 0.73817 | 0.70826 |
| Dense-1462 | 0.75654 | 83.24% | 0.77053 | 0.75489 |
| Cross-1462 | 0.80584 | 82.21% | 0.84123 | 0.80607 |
| Tree-1462 | 0.70595 | 84.34% | 0.73714 | 0.70549 |

On the [validation curves](/home/user/data/research/2026-12-29/index.html#treeStudy)
Tree was ahead of Dense at all 14 checkpoints after initialization
on each start. The first observed validation loss below 0.8 was at
60k updates for both Tree fits and 90k for both Dense fits. These are
descriptive checkpoint comparisons. The exact crossing times are unknown.

## Paired differences

The allowed Tree loss cost relative to Dense was +0.05 bits/byte
per start. A lead requires an upper interval below zero. Erasure
zeros the remote keys and values while leaving the slots present.

| Start | Tree − Dense | Tree − Cross | Erased − Tree |
|---|---:|---:|---:|
| 1461 | -0.05717 [-0.05779, -0.05659] | -0.14161 [-0.14235, -0.14089] | +0.00034 [+0.00032, +0.00036] |
| 1462 | -0.05059 [-0.05119, -0.05001] | -0.09990 [-0.10046, -0.09932] | +0.00063 [+0.00060, +0.00066] |

These are 95% paired bootstrap intervals over 128 consecutive 65,536-byte
blocks, 2,000 resamples with seed 146. They measure uncertainty over
these open passages with weights fixed. Optimization can vary with the
training device and initialization. Multiple stories share each sequence.

Tree passed both criteria on both starts. The difference extends
across the report set. Subtract the corresponding F157 Dense
`blocks[model].final` from the Tree array in the audit. All 128
differences were negative on each start. The ranges were −0.06901
to −0.04703 and −0.05943 to −0.04121. Each block is an aggregate
of eight 8,192-byte rows. Individual predictions can go either way.

At [2,048 bytes](../00156-story-normalized/README.md) the smaller
Tree advantages of 0.01391 and 0.00713 came from a control. This
longer comparison was planned after seeing a short-context result.
Row boundaries, draw order and devices differ across lengths. Do
not infer that extending context itself improves quality.

**What could explain the lead?** A local bias may help optimize a
small predictor on batches that cross story boundaries. Erasure
hurt Tree in all 128 blocks per start, yet it still beat Dense on
every block after erasure. Zeroing values and keys changes attention
competition too. Stacked layers can still pass information
across several local blocks. In [F160](../00160-summary-content/README.md)
unrelated summaries restored most of a different reader’s erasure
loss. A trained local-only control and a matched donor intervention
on Tree would separate competing explanations.

The [paired name test](../00158-normalized-name/README.md) used
the **2,048-byte** models. Tree got 6 and 4 pairs at gaps of
256–511 bytes while Dense got 107 and 116, each out of 128.
The 8,192-byte starts have yet to face that test. Keep memory
and ordinary loss separate when choosing the next version.

## Throughput and training budget

**Use [F159](../00159-normalized-cost/README.md) for speed.** Its
matched 4090 benchmark used identical shapes and disposable inputs.
At 2 × 8,192 the full update cost 16.752 ms with Dense, 11.152 with
Tree and 12.349 with Cross. Tree ran 1.502× as fast as Dense.
At 2,048 bytes it was a tie. There was no memory saving.

The actual Tree fits used a 4090 and the F157 comparisons used a
3090. Do not divide their training times to estimate speedup. The
table records launch eligibility and Tree cost in seconds, including
the 10% reserve in the required column. Peak includes training data.

| Start | Available s | Required s | Wall s | Updates s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| 1461 | 2,419.8 | 1,226.7 | 1,139.6 | 1,117.5 | 2,596 |
| 1462 | 1,275.5 | 1,253.5 | 1,140.4 | 1,118.2 | 2,596 |

The timing forecast was 1,115.2 seconds before buffering. The
first fit qualified the second, with 22.0 seconds to spare after
the larger reserve. Both completed before the 11:49 UTC training
cutoff. Each used about 19 minutes including evaluation and saves.
No inference acceleration was measured.

## Reading the continuations

[Compare all 96 continuations](/home/user/data/research/llm-fundamentals/exp_00161/001_stories/tree.html).
This exploratory [supplement](../dev/TREE_REVIEW.md) was defined
after the short Cross review and before sampling Tree. Each reader
gets the same eight prompts per start, temperature 0.8 and draws
14600–14607. Stop at a double newline or 720 new bytes. Include all
outputs once. Dense and Cross use the original F156 and F157 samples.
For Tree the cached FP64 decoder matched the parallel logits within
1.21 × 10⁻¹³ across the four fits. The samples are much shorter than
either context.

A fresh model reviewer for each context saw Tree and Dense side by
side in masked order. Each row counts eight continuations. Prompt
credits a relevant continuation. Fluent credits generally grammatical
and readable text. Consistent requires actors and events to remain
followable. Loop marks stalling repetition. The last two columns
count the double newline and a repeated sequence of eight words
automatically.

| Context | Reader | Prompt | Fluent | Consistent | Loop | End | Repeat |
|---|---|---:|---:|---:|---:|---:|---:|
| 2,048 | Dense-1461 | 4 | 1 | 0 | 2 | 8 | 0 |
| 2,048 | Dense-1462 | 6 | 3 | 0 | 2 | 8 | 0 |
| 2,048 | Tree-1461 | 5 | 3 | 0 | 2 | 7 | 0 |
| 2,048 | Tree-1462 | 6 | 2 | 1 | 1 | 6 | 0 |
| 8,192 | Dense-1461 | 6 | 1 | 0 | 3 | 7 | 0 |
| 8,192 | Dense-1462 | 2 | 1 | 0 | 2 | 4 | 0 |
| 8,192 | Tree-1461 | 6 | 3 | 0 | 0 | 6 | 0 |
| 8,192 | Tree-1462 | 6 | 4 | 0 | 2 | 5 | 1 |

At 8k the reviewer called 7/16 Tree samples fluent versus 2/16
Dense samples, and zero from either reader consistent. In the
[third prompt](/home/user/data/research/llm-fundamentals/exp_00161/001_stories/tree.html#8192/1461/3)
Tom gives his sister one of two apples. Tree introduces a ball
and has Tom thanking Tom. Dense switches to Tim and his toy.
The only Tree continuation rated consistent in the two sheets
was a brief adventure in town on the
[second 2k start](/home/user/data/research/llm-fundamentals/exp_00161/001_stories/tree.html#2048/1462/6).

The same Dense texts appeared beside Cross in F156 and F157.
Judgments on Dense consistency agreed on 15/16 short and 16/16
long samples. The earlier reviewer credited one short sample.
The new reviewer credited none. Near-total agreement on negatives
tells little about the ability to judge good stories. These few
familiar prompts, single draws and model judgments cannot
establish general writing quality. No human ratings were collected.

[Short review](/home/user/data/research/llm-fundamentals/exp_00161/001_stories/review-2048/summary.json) · [Long review](/home/user/data/research/llm-fundamentals/exp_00161/001_stories/review-8192/summary.json)

## Verification and reproduction

Both starts passed the setup and recovery checks. The input path
covered 201,088 shifted rows and both draws. The oracle recovered
all 8,388,608 report targets and rotated labels recovered zero.
The bigram scored 3.29849 bits/byte. Future edits left all five
tested prefixes unchanged. After eight steps the difference between
eager and captured weights was 0.061% of the eager displacement.

The audit restored each checkpoint, checked F157 identities and
aligned target blocks, and recomputed intact, validation and erased
scores. Maximum final logit error against the FP64 reference was
1.37 × 10⁻¹³. The [readout audit](/home/user/data/research/llm-fundamentals/exp_00161/001_stories/readout.json)
checked 34,603,008 target losses including both conditions. FP32
cross entropy with contiguous classes and FP64 cross entropy both
agreed with direct FP64 log-sum-exp at the fixed 2 × 10⁻⁶ absolute
and relative tolerances. Peak differences were 1.06 × 10⁻⁶ and
1.88 × 10⁻¹⁴. The class-strided FP32 diagnostic again exceeded the
tolerance on 775,718 targets. The largest aggregate difference
between the saved and recovered losses was below 1.8 × 10⁻⁸ bits
per byte. No training values or thresholds were changed.

The [CPU readback](../dev/tree_readback.py) matched all four
Dense and Tree final states exactly to their respective resume
files and recovered 100,000 updates from every optimizer counter.
Rebuilding the initial parameters from each seed produced matching
hashes within each pair. The first seed also matched the recorded
preflight hash. Run `make readback` alone with the archived F157
and F161 folders to reproduce the descriptive block counts.

Use the topic environment, F146 cache, verified F156, F157 and F159
artifacts and a new output. Set a future cutoff for reproduction.
The original training cutoff was 2026-12-29 11:49 UTC.
The closed exam stayed sealed.

```sh
export OUT=/tmp/rebuild-f161/001_stories CUDA_VISIBLE_DEVICES=1
export UNTIL="$(date -u -d '+1 hour' +%FT%T+00:00)"
make -C ../dev test_all
make test preflight
make run SEED=1461
make run SEED=1462
make verify
make readback
make -C ../dev test_all
make samples
```

[Training](../dev/tree_long.py) · [Paired verification](../dev/check_tree_long.py) · [Precise loss checks](../dev/story_precise.py) · [Fixed decoding](../dev/tree_samples.py) · [Masked comparison](../dev/TREE_REVIEW.md)
