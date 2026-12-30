# F381 · Find a known phrase and read what follows along one path

**Passed the access test · Exact returns remained rare** · [Plan](../tasks/00369-subword-traverse.md)
· [Gates](../tasks/00369-subword-traverse.json) · [Paths](../dev/traverse_path.py)
· [Study](../dev/subword_traverse.py) · [Tests](../dev/test_subword_traverse.py)
· [CPU audit](../dev/audit381.py) · [Path recount](../dev/audit381_paths.py)
· Sources `0629911e`, `783db6bf` · `exp/00381`

**One path through a 192-byte root found the correct passage
97.45% of the time. The entire answer came back in just 12.24%
of queries.** Even supplying the address raised that to only
12.53%. On this task, improving what the decoder can recover
would buy more than perfect routing.

On the very first quote, “upon a time, there was a popular”,
the reader opened the right passage. The original continuation
was “toy named Razor. Razor was a small”. The answer was
“toy named balls. Tim was a small”. On the next quote in
that story, it found the right place and got all eight IDs back.

## One query, one stored root

Divide a known 128-subword story excerpt into eight 16-ID passages.
Give the reader the first eight IDs of one passage in full. Ask
where that quote appeared and which eight IDs followed it.
The quote can start or end in the middle of a word. The address
and continuation are hidden. Use each passage once, independently.
This tests exact recall inside an already chosen root. It leaves
open search across stories, paraphrases and predicting new text.

The two [F357](../00357-subword-bitdepth/README.md) writers use
different training and precision. Three stores one 192-byte
message. The FP16 control stores 1,024 bytes. Both writers,
expanders and decoders stay frozen. Keep only the root. At each
turn the router scores two children by comparing the encoded quote
to keys predicted from the current packet. Open the chosen path,
then decode the second eight-ID leaf in the selected passage.
See [F364](../00364-subword-reencode/README.md) for how search keys
can differ even when the words are recovered exactly.

Use the first 128 subwords from each [F348](../00348-subword-gap/README.md)
arrival. The first 512 stories are pilots. The remaining 8,192
yield 65,536 open questions. Retain repeated quotes and break ties
by earliest address. Short quotes may also recur in training.
The closed exam remains sealed.


## Access and detail

Full decodes the entire record and chooses the passage matching
the most quote positions. Direct gets the true address. Wrong
is the same trained router given another story's quote with a
rotated position. The metric still looks for the original location
and answer. Shuffled uses the real query after training with
random assignments. Joint requires the right passage and exact
answer. The two count columns have denominator 65,536.

| Three-bit root | Correct location | Answer IDs right | Exact answer | Joint | Joint rate |
|---|---:|---:|---:|---:|---:|
| One path | 97.45% | 71.45% | 8,022 | 8,022 | 12.24% |
| Two paths | 97.82% | 71.71% | 8,052 | 8,052 | 12.29% |
| Full | 99.80% | 73.09% | 8,201 | 8,201 | 12.51% |
| Direct | Given | 73.22% | 8,212 | 8,212 | 12.53% |
| Wrong | 12.65% | 10.90% | 1,018 | 1,018 | 1.55% |
| Shuffled | 12.85% | 10.95% | 996 | 996 | 1.52% |

| FP16 root | Correct location | Answer IDs right | Exact answer | Joint | Joint rate |
|---|---:|---:|---:|---:|---:|
| One path | 98.38% | 90.15% | 34,239 | 34,238 | 52.24% |
| Two paths | 98.63% | 90.38% | 34,323 | 34,322 | 52.37% |
| Full | 99.99% | 91.56% | 34,744 | 34,744 | 53.02% |
| Direct | Given | 91.57% | 34,749 | 34,749 | 53.02% |

The primary one-path result exceeded the 60% location gate and
kept 8,022/8,212 (**97.69%**) of the exact answers possible
with a supplied address, above the required 70%. The location
gains in percentage points were +84.59 [84.30, 84.89] over Shuffled
and +84.79 [84.50, 85.08] over Wrong. Both lower bounds exceeded
30 points. Intervals use 5,000 paired resamples by entire story.

Of 65,526 questions with a unique eight-ID quote, one path found
63,857 locations and 8,020 joint answers at three bits. The FP16
totals were 64,469 and 34,234. With eight balanced locations,
chance accuracy is 12.5%.

## Which turn failed?

Most errors came at the first choice. For Three, 1,626 paths
went to the wrong half. Of 63,910 correct halves, 48 then went
to the wrong quarter. All 63,862 remaining paths reached the
right passage. At FP16 the three losses were 1,044, 18 and zero.

One-path location counts by true passage, each out of 8,192.

| Root | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Three | 8,030 | 7,987 | 7,994 | 7,942 | 7,969 | 7,969 | 7,990 | 7,981 |
| FP16 | 8,100 | 8,066 | 8,074 | 8,034 | 8,025 | 8,061 | 8,065 | 8,049 |

Keeping two paths until the last turn ranks choices by the
product of their local probabilities. At three bits it repaired
249 addresses and broke two. The gain in joint answers was just
30 in 65,536. At FP16 it repaired 164 addresses and broke none.
[F307](../00307-subword-descent/README.md) found a larger penalty
for committing early on a different task, matching a related
animal in another snippet without an exact quote.

## Price of one lookup

| Method | Parent expansions | Children generated | Branch pairs scored | Eight-ID leaves decoded |
|---|---:|---:|---:|---:|
| Supplied address, sparse implementation possible | 4 | 8 | 0 | 1 |
| One path | 4 | 8 | 3 | 1 |
| Two paths | 5 | 10 | 5 | 1 |
| Open all | 15 | 30 | 0 | 16 |

Count an expansion when a parent generates both its children.
An encoded quote costs one more leaf write for the learned routers.
Each turn scores the left and right branches without generating
them first. Keeping two paths expands both half roots. After
scoring their retained children, generate only the final winner's
16-ID passage and open that passage to reach the answer. The
supplied-address result is read from the full expansion for
comparison. Sparse reads actually ran with the stored root and
quote alone. The exhaustive audit runs separately.

This is per query, assuming no cached decoded text. All eight
questions share the same root. Decoding everything once and caching
it would use fewer expansions for eight lookups. These counts omit
the work in the projection heads. This test establishes neither
a wall-time speedup nor a scaling law.

Shared checkpoints add 27,088,177 bytes for Three or 27,090,649
for the FP16 writer, including expansion and decoding. Each
router file occupies 13,150,701 bytes. Those fixed costs are
separate from per-record storage.

## An exact store at the same price

For this particular task, pack the first six IDs of every quote
as one base-10,000 integer in ten bytes and its entire answer
in fourteen bytes. Eight entries cost 192 bytes. The reader can
find an exact prefix and read one answer directly. It got
65,518/65,536 joint returns, **99.97%**. The 18 misses were prefix
collisions. Given the address it returned every answer. Two
subwords per quote are missing, which limits other uses.

The full 128 IDs take 224 bytes at 14 bits each. An eight-ID
exact match found 65,531 locations with the earliest tie rule.
Training-unigram Huffman coding stored all report records
losslessly in 1,159,508 bytes, **141.54 bytes each** on average.
That includes the 10,000-byte codebook and two-byte lengths.
Individual frames used 121 to 175 bytes including those lengths.
This stream needs parsing to locate content and has no external
index. A neural encoding would need a different benefit to justify
its storage here.

## How the reader learned

Sample 131,072 consecutive 128-ID records from random offsets of
the F257 training stream. Form the 64- and 32-ID features by
descending from saved roots alone. At all three depths use the
known branch locations for supervision. One two-layer MLP per
depth predicts two normalized 128-dimensional keys. A fourth
predicts the corresponding three keys from each encoded quote.
Standardize inputs on training records. Multiply cosine scores
by 20. Weight local two-way and in-batch cross-entropy equally.
Use eight passes, 64 stories per update. Shuffled receives freshly
permuted assignments within each training story. All three fits
start identically and have 3,282,048 trainable parameters each.

| Pilot locations | Three | Shuffled | FP16 |
|---|---:|---:|---:|
| 0 | 11.72% | 11.72% | 12.11% |
| 500 | 94.04% | 13.40% | 93.80% |
| 2,000 | 95.73% | 12.74% | 96.19% |
| 4,000 | 96.07% | 11.23% | 97.09% |
| 8,000 | 97.12% | 12.48% | 97.80% |
| 16,384 | 97.17% | 12.65% | 98.39% |

All three passed their applicable stopping rules. Each writer
took about 196 seconds to prepare the training archive. The two
Three readers shared the same archive. Each head fit took about
14 seconds. This is one initialization on a reused open panel.

## Pilot

Both F357 writers reproduced their archived messages and choices.
Of 4,096 questions, direct addressing returned 511 exact answers
at three bits and 2,264 at FP16. Both surpassed the required 100.
Answer ID accuracy fell from 73.66% to 1.50% and from 92.08% to
1.47% with another story's message. Both exceed the required
30-point damage. Live one- and two-path reads agreed with
exhaustive replay. Rotating query order rotated results exactly.
A zero-rate update preserved the reader, a positive one changed it
and the frozen writers did not move.

## Reproduce

Use F257, F348 and F357 on the RTX 4090. See the [Makefile](Makefile).

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Review [setup requirements](../tasks/00369-subword-traverse.json)
and `$OUT/setup.json` before fitting.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Seven unit tests and both shared suites passed. A dry run exposed
a CPU audit error. The first recount kept references to arrays
that it then changed from raw scores to cumulative log probabilities.
An additional [CPU replay](../dev/audit381_paths.py) keeps the
raw values intact and independently multiplies probabilities.
It verifies the original cumulative scores and decisions before
comparing every visited logit. Synthetic checks cover ties and
unchanged inputs. Training and scoring code stayed unchanged.

A fresh process regenerated the two training archives, checked
the head checkpoints and reproduced every test read. The independent
CPU check replayed schedules, packet bytes, literal costs, branches,
selected answers, bounds and gates. Score files matched byte for
byte. See the [verified results](/home/user/data/research/llm-fundamentals/exp_00381/001_traverse/verified.json).
