# F544 · Read two past passages with one pass through a frozen language model

**Primary and secondary criteria passed** · [Plan](../tasks/00532-recsa-pointer.md) ·
[Checks](../tasks/00532-recsa-pointer.json) ·
[Scores](/home/user/data/research/llm-fundamentals/exp_00544/001_pointer/verified.json)

A **65,923-parameter** attention head retained **68.83%** of
[F524 Utility](../00524-recsa-utility/README.md)'s balanced gain on
the same [RareKeys](../00478-subword-lexbank/README.md) passages.
It runs the original model on recent text once and assigns a little
extra probability to subword IDs found in either of two old records.
It still made a majority of stories worse.

## Which word benefits?

One example of the mechanism is a sentence ending in the name of
a character already mentioned in the story. One forecast gives
the probabilities from recent text. A second distribution can
point to any of the 256 stored positions, informed by the same
reader state and by which subword precedes each position. Sum the
pointer probabilities at identical IDs, and mix the result with the
original forecast. The first question follows 96 observed IDs.
The next 31 forecasts see the true preceding words, one at a time.

For 3,072 open stories, each prediction is made twice. One archive
contains its source and the other omits it. Both archives have 49,152
records. Each column below represents **98,304** scored subwords.
First counts use the full 10,000-ID vocabulary. Harm counts stories
where the 32-ID continuation cost more than Recent. Positive savings
are fewer bits per subword. The baseline costs 2.411333 bits.

| Search and reader | Saved present | Saved missing | First present / missing | Harmed present / missing |
|---|---:|---:|---:|---:|
| Recent | 0 | 0 | 57,792 / 57,792 | 0 / 0 |
| RareKeys Count | .00312 | .00086 | 57,807 / 57,798 | 2,685 / 2,830 |
| RareKeys Wrong | −.00298 | −.00277 | 57,776 / 57,809 | 2,512 / 2,525 |
| **RareKeys Pointer** | **.02312** | **.00633** | **57,887 / 57,833** | **1,850 / 2,160** |
| RareKeys Utility | .03676 | .00604 | unavailable | 1,620 / 2,048 |
| Fold Count | .00198 | .00031 | 57,795 / 57,786 | 2,717 / 2,849 |
| Fold Wrong | −.00221 | −.00252 | 57,791 / 57,777 | 2,503 / 2,540 |
| Fold Pointer | .01517 | .00120 | 57,856 / 57,762 | 1,958 / 2,193 |

Count learns its own gate but spreads memory probability uniformly
over positions. Wrong rotates passage pairs across questions and
recomputes their cosines. Fold uses [F538](../00538-recsa-chain/README.md)'s
first two Wide leaves. Utility is the archived three-view forecast
for RareKeys only. Its archive contains target costs without the
full-vocabulary first choices. The machine-readable Fold section
repeats Utility as an external reference.

| Pointer savings or advantage | RareKeys estimate [95% interval] | Fold estimate [95% interval] |
|---|---:|---:|
| Present vs Recent | .02312 [.01992, .02655] | .01517 [.01241, .01812] |
| Missing vs Recent | .00633 [.00430, .00850] | .00120 [−.00052, .00306] |
| Balanced vs Recent | .01473 [.01240, .01718] | .00819 [.00618, .01031] |
| Balanced vs Count | .01273 [.01072, .01483] | .00704 [.00518, .00891] |
| Balanced vs Wrong | .01760 [.01524, .02012] | .01055 [.00854, .01269] |

Intervals use 5,000 paired bootstrap draws within shard. Both banks
and all tokens stay together. Fold met the missing harm limit of
.003 bits. Its interval includes zero savings and it lost 30 first
choices there. Even the primary improved first choices by only
95 and 41, under .10 percentage points each.

| Memory | Mean gate | Target in records | Saved if in records | Saved otherwise |
|---|---:|---:|---:|---:|
| RareKeys present | 1.424% | 62,579 | .04926 | −.02267 |
| RareKeys missing | 1.296% | 60,726 | .02471 | −.02336 |
| Fold present | 1.912% | 58,625 | .04574 | −.03000 |
| Fold missing | 1.847% | 56,146 | .02597 | −.03178 |

When the answer is outside both records, assigning probability
to memory reduces its probability by exactly the gate fraction.
Those losses are structural. A missing original source can still
leave relevant subwords elsewhere. Counting the words alone
captures very little of the gain. An important next control is to
keep the same passage and change only its purported answer.

## Fit and verification

We sampled 32,768 F257 training windows and 4,096 validation
windows, separate by passage and question, excluding F478 records,
questions and target strings. Each occurrence receives one exact
search allowing its older record and one excluding it. The real
record appeared among the best two on 39.06% and 53.27% of eligible
fit and validation cases respectively. The training search costs
32,768² + 4,096² comparisons once. No forced positive.

Each arm ran 8,192 AdamW updates. The 16,705-parameter Count gate
selected step 2,048, saving .00182 validation bits. Pointer selected
step 4,096, saving .01404. At 8,192 the respective savings had
fallen to .00089 and .01273. No test scores entered selection.
The F258 original reader and F370 locator stayed frozen.

One reader pass processes 127 input positions for each 32-ID
continuation, with 32 vocabulary projections. Pointer adds two
128-ID record reads, 256 key and 32 query projections to width
64, 8,192 attention scores and 32 gate calls. It can share the
reader's token table. Retrieval itself remains separate and the
CPU probability scatter in this verification code prioritizes
repeatability. These counts establish no end-to-end speedup.

Use the [Makefile](Makefile) and a fresh OUT on the RTX 4090.
Run `make test preflight`, inspect setup and admit, then `make run verify`.
Controls included all 6,144 Recent forecasts, changed unseen
suffixes, swapped candidate slots, a planted predecessor match,
normalization and actual updates. Fresh replay reconstructed
all checkpoint evaluations, decisions and forecasts exactly.
The [independent CPU audit](../dev/audit544.py) reconstructed
probabilities with double precision, checked every correct ID and
first choice, and reproduced the paired results and work. Outside
memory all IDs are scaled equally, so only the original winner and
the 256 memory positions are needed to certify the full maximum.
Both development suites passed. One seed, repeated open stories,
known resumption times and teacher forcing limit the conclusion.
