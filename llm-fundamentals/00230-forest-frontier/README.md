# F230 · Can fixed nodes replace moving bands?

**Passed on the shifted prompts** · [Plan](../tasks/00218-forest-frontier.md)
· [Kernel](../dev/forest_attention.py) · [Driver](../dev/forest_frontier.py)
· [Tests](../dev/test_forest_frontier.py) · [Recount](../dev/audit230.py)
· Source `9cf7db3f` · `exp/00230`
· [Measurements](/home/user/data/research/llm-fundamentals/exp_00230/001_canopy/verified.json)

**The recent-first tree recovered 113 and 103 distant name pairs
against 83 and 78 for Fold128.** It used the same number of
attention entries, nearly matched Fold128's ordinary text loss
and processed prompts at 1.57× Dense speed. In the last layer,
115 of 128 distant first names had individual entries. This
could be a larger exact window doing most of the work. Check
that possibility before crediting the compressed entries.

## What changed

Use the two frozen [F157](../00157-story-normalized-long/README.md)
TinyStories models. Each attention layer always reads the current
causal 128-byte block and one previous block in layers 1–3, four
in layer 4. The original Dense model sees everything. In the
alternatives, each older block forms one leaf with 128 ordered
key and value pairs. For the tree, combine siblings by concatenating
them and averaging adjacent pairs. The parent has 128 entries.
A parent spanning eight leaves represents eight tokens per entry.
Add the logarithm of this count to each attention logit. Replacing
a parent with both children preserves total represented token count.

For n older blocks, Roots reads one root per set bit of n. Recent
spends the remaining budget splitting the newest splittable node
until it reads bit_length(n) nodes. Old does the same at the other
end. [Fold128](../00223-fold-front/README.md) also reads this many
groups of 128 entries, but always relative to the exact window.
Its age bands slide as the prompt grows. A tree address refers to
the same interval throughout this prompt. A later read can use a
child even after a parent exists. No content cues or training.

| Older blocks | Roots | Recent | Old |
|---:|---|---|---|
| 7 | 4 + 2 + 1 | 4 + 2 + 1 | 4 + 2 + 1 |
| 8 | 8 | 4 + 2 + 1 + 1 | 1 + 1 + 2 + 4 |
| 9 | 8 + 1 | 4 + 2 + 2 + 1 | 2 + 2 + 4 + 1 |

The eight-leaf root is a new node. It leaves all three older
roots and the eighth leaf intact. The implementation constructs
all completed levels in parallel per layer per prompt and gathers
only legal intervals for each block. Fixed block size, heads and
width give linear node construction and O(n log n) prompt
attention and gathered entries. The parallel working tensors take
more space than an incremental set of active nodes. Nothing is
carried across prompts or parameter changes in this test.

## What the reader remembers

Use the same open [F217](../00217-prompt-shift/README.md)
entries with a 6,144-byte prefix as [F227](../00227-fold-placement/README.md).
Each of 128 stories per gap has two possible first spellings and
two possible completions. Sum the log probabilities of every byte
of each completion. A pair wins only when both earlier spellings
lead to strict preference for that same spelling later. Medium
and far mean 256–511 and at least 640 intervening bytes. Bits
are the mean cost of the correct complete spelling, lower is
better. The last column shows gains and losses on far stories
relative to Dense.

| Start | Reader | Medium | Far | Medium bits | Far bits | Far gained / lost |
|---|---|---:|---:|---:|---:|---:|
| 1461 | Dense | 120 | 106 | 2.63 | 4.81 | 0 / 0 |
| 1461 | Fold128 | 122 | 83 | 2.61 | 6.56 | 8 / 31 |
| 1461 | Roots | 123 | 84 | 2.51 | 6.58 | 9 / 31 |
| 1461 | Recent | 123 | 113 | 2.60 | 5.08 | 13 / 6 |
| 1461 | Old | 123 | 84 | 2.51 | 6.58 | 9 / 31 |
| 1462 | Dense | 119 | 103 | 2.53 | 4.68 | 0 / 0 |
| 1462 | Fold128 | 118 | 78 | 2.71 | 6.52 | 7 / 32 |
| 1462 | Roots | 117 | 79 | 2.70 | 6.57 | 8 / 32 |
| 1462 | Recent | 117 | 103 | 2.61 | 5.11 | 9 / 9 |
| 1462 | Old | 117 | 77 | 2.69 | 6.58 | 6 / 32 |

Recent passed the 80% fraction of Dense's count for each seed and
gap. Relative to Fold128, it gained 30 far pairs and lost none
at 1461, gained 26 and lost one at 1462. Paired 95% intervals
for that net improvement were +16.4 to +31.3 and +12.5 to +26.6
percentage points. Against Dense both intervals included zero.
A higher pair count can coexist with higher cost for the correct
answer. The two metrics answer different questions.

At the first byte of the second name, Fold128 kept all bytes
of 66 far first names as individual entries in layer four. Roots
and Old kept 64. Recent kept 115. At the preceding query that
predicts this byte, Recent also kept 115. All four methods had
all 128 medium names available individually in layer four.
Individual entries refer to the key and value grouping at this
layer. Earlier computations may already have altered their contents.

## Ordinary text and resources

The 32 report prompts each have 8,192 bytes. BPB is the mean
negative log probability in bits per next byte. Time is median
wall time in milliseconds for all 32 resident prompts in pairs.
Speed is the median of within-order Dense ratios. Peak is the
maximum PyTorch allocation in MiB, including resident tensors.

| Reader | BPB 1461 / 1462 | ms | Speed | Peak MiB |
|---|---|---|---|---|
| Dense | 0.75948 / 0.74983 | 315 / 315 | 1.00× / 1.00× | 262 / 274 |
| Fold128 | 0.78060 / 0.77727 | 251 / 251 | 1.26× / 1.26× | 773 / 785 |
| Roots | 0.80036 / 0.79952 | 199 / 199 | 1.58× / 1.58× | 829 / 841 |
| Recent | 0.78093 / 0.77773 | 201 / 201 | 1.57× / 1.57× | 829 / 841 |
| Old | 0.79681 / 0.79578 | 199 / 199 | 1.58× / 1.58× | 829 / 841 |

Recent stayed within 0.005 BPB of Fold128, trailing by 0.00033
and 0.00045. It beat Old by 0.01588 [0.01432, 0.01744] and
0.01806 [0.01613, 0.02017] BPB. Both passes cost roughly
0.02–0.03 BPB relative to Dense. Intervals use 5,000 paired
bootstrap resamples of whole passages or whole stories per gap
and start. The same open cases recur across studies.

Across four layers for one head per layer, Recent, Old and Fold128
each spend 29,589,504 legal query-key pairs. Roots spends
21,200,896. All four implementations pad to 35,618,816 rectangle
positions. The three trees build 470 remote nodes including leaves
across all four layers. The 1.25× throughput check passed for
Recent. This is FP32 forward inference on one RTX 4090, four
warmed orders with synchronization including packing and logits.
It measures neither training nor cached decoding. The high peak
is a cost of the parallel implementation. The second start carries
about 12 MiB more live tensors across every policy.

## Checks and reproduction

All 186 layouts agreed with an independent binary counter. Appending
blocks never changed a completed node in the 62 extension checks.
The maximum independent attention discrepancy over 24 rows was
1.41e−6 and the pilot spelling discrepancy was 1.34e−13 bits.
Future edits had zero prefix effect and changed later logits by
at least 23.0 at their maximum. Dense name scores and both
ordinary reference arrays matched exactly. Reloading the weights
and using alternate FP64 reductions confirmed the result. The
decision and paired transitions were independently recounted.
Three dedicated CPU tests and the shared suite passed.

Use the archived dependencies in the [Makefile](Makefile), the
topic Python environment and F146 cache. From this directory,
set CACHE to an absolute path containing the F146 streams.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

After checking setup against the
[numerical gates](../tasks/00218-forest-frontier.json), run
in the same shell.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

The next comparison is [F234](../00234-forest-window/README.md).
It reuses scattered rather than shifted positions, masks merged
nodes and checks a same-budget exact window.
