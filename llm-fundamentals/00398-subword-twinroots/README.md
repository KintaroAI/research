# F398 · Two shorter roots at the same 192-byte price

**Success** · [Plan](../tasks/00386-subword-twinroots.md)
· [Gates](../tasks/00386-subword-twinroots.json)
· [Paths](../dev/twinroots_path.py)
· [Study](../dev/subword_twinroots.py) · [Tests](../dev/test_subword_twinroots.py)
· [CPU audit](../dev/audit398.py) · Source `3169e8e3` · `exp/00398`

**Two roots gave 13,964 complete returns at the right address,
up from 8,022 in the same space.** Location accuracy rose from
97.45% to 98.46%. The big change came after locating the passage.
With the address given, two roots still recovered 5,915 more
complete answers. With the reader choosing, the difference
was 5,942. Most of the improvement came from preserving
recoverable details.

In the first story's third passage, the continuation was
“wanted to have a Razor car because it”. The longer message
gave “wanted to have a story car because it”. The shorter
pair recovered the name but changed the sentence to “wanted
to have a Razor car or it”. Both found the right passage.
Even the better configuration returned only 21.31% of
answers in full. The exact six-ID prefix control restored
99.97% in the same space.

## Read one answer

Take the first 128 TinyStories subwords of each
[F348](../00348-subword-gap/README.md) arrival, in the same
order as [F381](../00381-subword-traverse/README.md).
Each of eight passages gives the reader its opening eight
subwords. The challenge is to find that passage and return
its next eight subwords. Joint success requires both. A
subword can be a word fragment or punctuation. One lookup
sees one supplied quote and the stored record. It has no
access to the original children, passage location, true
continuation or other lookups.

* **Three** keeps one [F357](../00357-subword-bitdepth/README.md)
  root of two 256-component vectors, three bits per scalar.
  It proposes one key per half from the joint root.
* **Hybrid** keeps two independent [F367](../00367-subword-shortbits/README.md)
  roots of 64 IDs. Each uses two vectors, alternating one-
  and two-bit fields. Reading starts by generating one key
  per closed root with a shared projection. The query compares
  them and activates one root. The two subsequent choices
  follow the same logic as Three.

Both configurations cost 192 bytes per record. Their writers
continued from the same [F324](../00324-subword-deepcopy/README.md)
source on matched data. Splitting changed their training,
precision, depth, number of vectors and the router's first
projection. This measures the whole choice at equal stored
bytes. It cannot separate those effects.

The first 512 stories qualified the setup. The rest supplied
65,536 questions on 8,192 open report stories. Repeated quotes
remain eligible, with ties going to the earliest address.
The closed exam stayed sealed.

## Access and answer detail

One path and Two paths use the actual sparse decoder. Two paths
ranks by cumulative log probabilities, retaining two candidates
through the penultimate choice. Full decodes everything and
chooses the passage matching the most query positions. Direct
reads from the true address. Shuffled trains with shuffled
quote assignments and gets real queries. Wrong gives the
trained reader a rotated quote from another story, scored on
the original question. The count columns have denominator 65,536.

| Three · one root | Location | Answer IDs right | Whole answers | Joint | Joint rate |
|---|---:|---:|---:|---:|---:|
| One path | 97.45% | 71.45% | 8,022 | 8,022 | 12.24% |
| Two paths | 97.82% | 71.71% | 8,052 | 8,052 | 12.29% |
| Full | 99.80% | 73.09% | 8,201 | 8,201 | 12.51% |
| Direct | Given | 73.22% | 8,212 | 8,212 | 12.53% |
| Shuffled | 12.85% | 10.95% | 996 | 996 | 1.52% |
| Wrong | 12.65% | 10.90% | 1,018 | 1,018 | 1.55% |

| Hybrid · two roots | Location | Answer IDs right | Whole answers | Joint | Joint rate |
|---|---:|---:|---:|---:|---:|
| One path | 98.46% | 77.84% | 13,964 | 13,964 | 21.31% |
| Two paths | 98.72% | 78.03% | 13,984 | 13,984 | 21.34% |
| Full | 99.83% | 78.88% | 14,116 | 14,116 | 21.54% |
| Direct | Given | 78.99% | 14,127 | 14,127 | 21.56% |
| Shuffled | 22.57% | 19.24% | 3,071 | 3,071 | 4.69% |
| Wrong | 12.35% | 11.40% | 1,735 | 1,735 | 2.65% |

All differences below are in percentage points.

| One path, Hybrid minus comparison | Estimate | 95% paired interval | Required lower bound |
|---|---:|---:|---:|
| Joint vs Three | +9.067 | [+8.725, +9.413] | 2 |
| Answer IDs vs Three | +6.396 | [+6.225, +6.567] | 2 |
| Locations vs Shuffled | +75.887 | [+75.534, +76.215] | 30 |
| Locations vs Wrong | +86.107 | [+85.849, +86.380] | 30 |

Resample 8,192 stories with replacement 5,000 times, seed
3981. The two other requirements were 95% location accuracy
and 70% of Direct's joint answers. Hybrid retained
13,964/14,127 (98.85%).
Among 65,526 queries with unique quotes within a
story, Hybrid found 64,521 locations and kept
13,962 whole answers there.

## Where did the choices differ?

| One path | Right half | Right quarter | Right passage | Eligible joint answers lost to routing |
|---|---:|---:|---:|---:|
| Three | 97.52% | 97.45% | 97.45% | 190 |
| Hybrid | 98.58% | 98.46% | 98.46% | 163 |

The shuffled control still carried a signal. Hybrid found
the correct half 91.19% of the time even when training
quotes were reassigned within a story. Three was at 49.77%.
For Hybrid the next two conditional choices were 49.33% and
50.18%. The advantage appeared at the first choice. With
another story’s query, Hybrid reached just 50.08% on the
first choice.

Shuffling within a record preserves which story contains the
quote. An in-batch loss can still use that information. Shared
projections of independent halves may therefore learn a useful
lookup signal even under shuffled labels. This is one explanation
to test. The shuffled condition breaks exact assignments while
preserving genuine supervision at story level.

| Location by passage | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Three | 98.02% | 97.50% | 97.58% | 96.95% | 97.28% | 97.28% | 97.53% | 97.42% |
| Hybrid | 98.93% | 98.75% | 98.52% | 98.24% | 98.00% | 98.38% | 98.50% | 98.35% |

For Hybrid, keeping two paths repaired 171
locations and lost 0. The net change in joint hits
was +20. Exchanging the two stored
packets while leaving the question fixed reversed the top
choice and preserved the decoded words on all 65,536
queries without ties. There were 0 top-level ties.

## Work per lookup

A parent expansion produces both children. A projection here
means running one branch MLP on one parent. Three generates
two keys in one projection per decision. Hybrid's first decision
uses a separate application of the same projection to each
of the two stored packets. Both methods encode the eight-ID
query once and project it once into three keys, one per decision.
Those constant query costs are additional to the table.

| Method | Parent projections | Branch keys scored | Parent expansions | Children generated | Eight-ID leaves read |
|---|---:|---:|---:|---:|---:|
| Three · one path | 3 | 6 | 4 | 8 | 1 |
| Hybrid · one path | 4 | 6 | 3 | 6 | 1 |
| Three · two paths | 5 | 10 | 5 | 10 | 1 |
| Hybrid · two paths | 6 | 10 | 4 | 8 | 1 |
| Three · full | 0 | 0 | 15 | 30 | 16 |
| Hybrid · full | 0 | 0 | 14 | 28 | 16 |

Given the address, a sparse reader could use four expansions
for Three or three for Hybrid without computing any keys.
The Direct results here use the corresponding words from the
full read. Every sparse answer was checked against the full
words at its chosen location. The exhaustive scoring table
was independently computed for auditing. A cache would change
the cost of multiple queries. These counts do not establish
a timing advantage or how retrieval scales across stories.

## A better store for this task

F381 also packed the six opening IDs of each quote into
ten bytes in base 10,000. Fourteen more bytes kept all
eight answer IDs. Eight entries fit in 192 bytes. This
literal prefix lookup got **65,518 joint answers, 99.97%**.
The 18 failures were collisions. With the true address it
returned every answer. It drops two quote IDs per passage.
The full 14-bit record costs 224 bytes and exact prefix
lookup got 65,531 correct locations. Lossless unigram Huffman
coding of the same report records averaged **141.54 bytes**
including a 10,000-byte codebook and lengths. It can require
decoding a whole record and incurs additional costs for
indexing. Exact text remains the stronger storage choice here.

## Training and checks

Keep both writer and decoder frozen. Use F381's 131,072
training starts, batches of 64, eight passes, initialization
seed 3814, shuffle schedule and AdamW settings. Train one
reader on true addresses and another on randomly permuted
quote assignments within each batch row. Share the same
input features and initial weights. The 1,024-unit GELU
heads produce 128-component keys from standardized inputs.
Compare using cosine times 20. At each decision weight local
and in-batch cross-entropy equally. Warm up for 500 updates to
.0005 then decay by cosine to .00005. Clip gradient norm at
one. Stop the real fit below 25% pilot location accuracy at
both 2k and 4k. The shuffled control is exempt.

| Pilot locations | Three · F381 | Hybrid | Hybrid shuffled |
|---|---:|---:|---:|
| 0 | 11.72% | 11.96% | 11.96% |
| 500 | 94.04% | 96.73% | 23.44% |
| 2,000 | 95.73% | 97.92% | 23.95% |
| 4,000 | 96.07% | 97.90% | 22.80% |
| 8,000 | 97.12% | 98.41% | 22.12% |
| 16,384 | 97.17% | 98.41% | 21.90% |

Training feature preparation took 146.4 seconds.
The true and shuffled readers ran 16,384 and
16,384 steps in 14.2 and 14.2
seconds. This is one hardware run. Each new reader has
3,150,848 parameters. Its checkpoint takes 12,625,901 bytes
in addition to the 27,087,205-byte writer and decoder.
Three has 3,282,048 reader parameters, a 13,150,701-byte
reader and a 27,088,177-byte writer and decoder. These fixed
costs sit outside the per-story byte budget.

The original F367 Hybrid messages and decisions all reproduced.
Direct reading restored 919 of 4,096 pilot answers, above 100.
Its 79.44% ID accuracy fell to 1.45% with another story's
packets. This surpassed the 30-point damage requirement. The
pilot had no top-level ties and all 4,096 swapped queries
selected the corresponding other side. Both live widths
matched the full choices and selected words. Query ordering,
synthetic ties, gradients and unchanged frozen checkpoints
passed before fitting.

The same panel informed several earlier studies. The intervals
describe variation across those stories at one initialization.
Retrieval here starts inside one supplied record with exact
quotes and known boundaries. Searching across unrelated records,
paraphrased cues and unrestricted text generation remain open.

## Reproduce

Use the [Makefile](Makefile) with F257, F348, F357, F367
and F381 on the RTX 4090.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Inspect `$OUT/setup.json` against the [gates](../tasks/00386-subword-twinroots.json)
before admission.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Five unit tests and both shared suites passed. Another
process regenerated the frozen training features, reader
validation decisions and all live report reads. A CPU
audit reconstructed schedules, message bytes, exhaustive
choices, visited scores, swap behavior, continuations,
paired intervals and decisions. The two files match byte
for byte. See the [verified results](/home/user/data/research/llm-fundamentals/exp_00398/001_twinroots/verified.json).
