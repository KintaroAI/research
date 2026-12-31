# F583 · Pair lookup measured through the final forecasts

[Plan](../tasks/00571-recsa-paircost.md) · [Checks](../tasks/00571-recsa-paircost.json)
· [Runner](../dev/recsa_paircost.py) · [Native code](../dev/recsa_paircost.cpp)
· [Indexes](../dev/recsa_paircost_index.py) · [Controls](../dev/recsa_paircost_data.py)
· [Timing](../dev/recsa_paircost_time.py) · [Tests](../dev/test_recsa_paircost.py)
· [CPU checks](../dev/audit583.py) · Source `374988a6` · Tag `exp/00583`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00583/001_paircost/verified.json)
· [Timing observations](/home/user/data/research/llm-fundamentals/exp_00583/001_paircost/timings.json)

**Half passed the practical time test.** It took 131.63 ms per
128 trials. In paired rounds it took 1.17% longer than Sample,
0.90% longer than Mix and 30.99% less time than Wide. All six
methods reproduced the archived forecasts on both banks.

Keeping 16 nominees and two reads per trial lets us compare the
prices of different searches. Half used the same average of 65.41
posting visits as Sample and Mix. Its additional pair directory
occupied 14.40 MB per bank. Relative to Sample it found 130 more
sources and saved another .001231 balanced bits per subword
[.000655, .001839]. Relative to Mix it found 143 more and saved
.001148 [.000557, .001773]. Wide still found 181 more than Half
and saved another .001328 [.000559, .002065]. Those differences
and intervals are inherited from [F571](../00571-recsa-pairclue/README.md).
The timing is new.

**The 2% speed target against Original failed.** F578's 10.8%
time saving for pair lookup alone became 0.48% on the full path,
with one or more rounds going the other way. Half retained all
choices and freed 7.88 MB per bank. Keep it for the space saving.

The larger expense is reading. Half took 8.84 times as long as
Recent for a mean .022533 bits saved per subword. With the true
passage missing, 4,022 of 6,144 continuations got worse despite
a favorable mean. Ranking and reading alone took about 85 ms.
A useful next test would measure selective second reads on this
panel, including the actual scheduling overhead and missing-source
harm. [F576](../00576-recsa-secondvalue/README.md) saved work in
the reader and fell short of its 95% gain retention target.

## What runs for each question

Reuse [F561](../00561-recsa-doublebank/README.md)'s two banks
of 98,304 records, each with 49,152 earlier and 49,152 later
passages. All 6,144 questions run against both banks. Their
exact source is in one bank. The other lacks the source
and some distractors differ. Each record stores 128 subwords.
Skip the next 96, observe 96, then forecast 32 with the true
ID revealed after each prediction. The resumption time is
known. The whole evaluation uses previously studied open
stories and frozen model weights. The closed exam stayed sealed.

Encode the visible words with F370. Use the CPU beam from
[F565](../00565-recsa-mixcost/README.md) extended to 15 levels
over the archived folded keys, order and FP16 summaries. Rebuild
the combined root and the missing root of the earlier half.
Both search indexes receive the live question. The tree and
lexical paths run serially. Each yields 16 proposals. Alternate
them tree first, skipping repeated addresses until 16 distinct
candidates remain.

* **Mix** uses the earliest 16 addresses for each of up to
  eight rare lexical clues. **Sample** keeps 16 by the F561
  fixed random priority per record. Both use beam 29, scoring
  642 internal vectors and 87 leaves.
* **Half** gives up to half of Sample's actual posting count to
  unordered pairs of rare subwords, spending the rest on Sample.
  Select the 16 query tags using F471's fixed training table.
  Probe lists with [F578](../00578-recsa-pairstop/README.md)'s
  packed directory and exact early stopping. **Original** uses
  the full pair probe and the original address representation.
  Both implement [F571](../00571-recsa-pairclue/README.md) Half.
* **Wide** uses beam 64 with 1,278 internal and 192 leaf scores.
  It takes the earliest 16 addresses from up to 16 clues.
* **Recent** predicts from the visible words without retrieval.

All lexical searches rescore distinct reached records using
the same full lexical overlap. The native code uses an exact
integer sum of the binary64 rarity weights in units of 2⁻⁷²,
then converts to binary64 and resolves ties by smaller address.
We check the weights are representable before serving.

For each of the 16 finalists, [F557](../00557-recsa-liverank/README.md)
recomputes its two half keys from the original 128 subwords.
[F548](../00548-recsa-admitted/README.md) Found scores each
using four vector similarities and 16 lexical features, retaining
the best two. [F546](../00546-recsa-sharedprice/README.md)
Shared reads both and weighs their forecasts with Recent by
visible evidence. The reader processes 637 hidden positions
and 352 vocabulary outputs per question, including Recent.
Recent alone uses 127 positions and 32 outputs.

## Quality and total time

Use the verified F561 and F571 gains after matching every live
decision and per-target cost. Savings are relative to Recent's
2.412449 bits per predicted subword. Positive values mean lower
log loss. Balanced averages source-present and missing trials.
Hits count cases where the earlier source reached a finalist
slot or one of the two reader slots, out of 6,144. Harm counts
missing questions worse than Recent across the 32 outcomes.

| Policy | Hits in 16 | Hits in two | Present | Missing | Balanced | Harm | Median ms per 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recent | — | — | 0 | 0 | 0 | 0 | 14.83 |
| Mix | 2,501 | 2,117 | 0.036552 | 0.006217 | 0.021384 | 4,051 | 130.40 |
| Sample | 2,510 | 2,130 | 0.036581 | 0.006022 | 0.021302 | 4,064 | 130.11 |
| Half | 2,662 | 2,260 | 0.038618 | 0.006447 | 0.022533 | 4,022 | 131.63 |
| Original | 2,662 | 2,260 | 0.038618 | 0.006447 | 0.022533 | 4,022 | 132.29 |
| Wide | 2,927 | 2,441 | 0.041050 | 0.006671 | 0.023860 | 3,985 | 190.27 |

## Synchronized timing

One RTX 4090 and a single CPU thread on an AMD EPYC 7702P.
Time 32 fixed questions per cohort in each bank sampled without
replacement, seed 5831. Add the two calls of 64. Use one warmup,
then twelve rounds rotating the first method. Verify GPU
exclusivity at round boundaries. Synchronize at query encoding,
Found selection and reader boundaries. Include transfers and
returning work counters. The host remains shared.

Each row is the median per stage in milliseconds for the 128
queries. Stage medians need not add to the total median. Range
shows the fastest and slowest total. Post includes all lexical
terms, tag selection and the pair directory where applicable.
Rank includes live half encodings, interaction features, Found
scoring, taking the best two, and computing their cosines.

| Method | Key | Tree | Post | Merge | Rank | Read | Total | Total range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recent | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 14.83 | 14.83 | 14.56–15.00 |
| Mix | 2.42 | 11.88 | 29.23 | 1.04 | 18.65 | 66.88 | 130.40 | 126.47–131.57 |
| Sample | 2.38 | 11.90 | 29.34 | 1.03 | 18.50 | 66.79 | 130.11 | 126.36–133.90 |
| Half | 2.37 | 11.89 | 30.58 | 1.08 | 18.53 | 66.77 | 131.63 | 128.03–132.71 |
| Original | 2.40 | 11.78 | 31.06 | 1.03 | 18.80 | 66.91 | 132.29 | 128.76–133.09 |
| Wide | 2.42 | 22.92 | 77.08 | 1.08 | 19.81 | 66.91 | 190.27 | 185.38–192.40 |

Median ratios divide times within each matched round. The
practical test requires Half at most 1.10 times each of Sample
and Mix, and at most .95 of Wide. Test .98 of Original separately
to see whether the compressed pair search gives a measurable
end-to-end saving. Lower ratios are faster. Ranges use all twelve
paired ratios.

| Compare against | Half time ratio | Ratio range | Comparator over Recent |
|---|---:|---:|---:|
| Recent | 8.8400 | 8.6915–9.0088 | 1.0000 |
| Mix | 1.0090 | 0.9964–1.0161 | 8.7672 |
| Sample | 1.0117 | 0.9890–1.0196 | 8.7459 |
| Half | 1.0000 | 1.0000–1.0000 | 8.8400 |
| Original | 0.9952 | 0.9902–1.0019 | 8.8879 |
| Wide | 0.6901 | 0.6876–0.6967 | 12.8191 |

## Storage and preparation

The timed path shares text, folded keys, tree summaries and
ordering. The lexical lookup table has 2²⁰ slots with three
32-bit fields each. One flat posting array stores the first
or priority-selected addresses for a policy. The benchmark
holds both alternatives and both pair directories for side-by-side
measurements. The per-policy figures below include only deployed
arrays for that path. Fixed model weights, evaluation anchors,
host objects, output buffers and transient workspace are excluded.
The 48 MiB per bank for precomputed half embeddings are avoided.

| Per bank in bytes | First | Second |
|---|---:|---:|
| Stored subwords | 25,165,824 | 25,165,824 |
| Folded keys | 25,165,824 | 25,165,824 |
| Tree nodes | 16,776,960 | 16,776,960 |
| Tree order | 393,216 | 393,216 |
| Lexical hash table | 12,582,912 | 12,582,912 |
| One posting policy | 8,038,292 | 8,040,428 |
| Rarity by bank count | 786,440 | 786,440 |
| Letter flags | 10,000 | 10,000 |
| Training frequency table | 40,000 | 40,000 |
| Training rarity table | 80,000 | 80,000 |
| Original pair index | 22,279,620 | 22,279,938 |
| Compact pair index | 14,402,564 | 14,402,564 |
| Mix, Sample or Wide | 88,919,468 | 88,921,604 |
| Half total | 103,442,032 | 103,444,168 |
| Original total | 111,319,088 | 111,321,542 |

Sample priorities determine the stored order at build time.
Incremental use would also need 786,432 bytes for the record
priorities per bank, plus mutable lists. The compact pair
layout here is static. Each timed batch pads the 64 visible
queries to 512 for encoding. For 64 questions the 16 chosen
records give 1,024 candidates per half, with no such padding.
The reader uses tiles of 32. These are batched forecasts under
teacher forcing, with the causal mask active.

| Serial setup seconds | First | Second |
|---|---:|---:|
| Assemble tree from archives and build fixed weights | 0.144 | 0.141 |
| Build lexical tables and posting orders | 35.196 | 37.187 |
| Tag records and build both pair layouts | 1.150 | 1.158 |

Preparation times include a shared Python construction of all
lexical alternatives, including the F561 latest-address control
as part of its original builder. They exclude loading archives,
initial key encoding, training, compilation, validation and
model loading. They are descriptive observations of the offline
builder. Downstream measurements use the native arrays.

## Verification

| Method | Largest per-target absolute difference from archive, bits |
|---|---:|
| Recent | 0 |
| Mix | 5.329e-15 |
| Sample | 5.329e-15 |
| Half | 4.441e-15 |
| Original | 4.441e-15 |
| Wide | 4.441e-15 |

The qualification recovered all six methods on 128 actual trials.
Rotating lexical proposals changed 128 merged lists. The full
run and fresh replay checked every tree leaf order, every final
candidate ID, every pair posting, both selected records and all
32 per-target prices. The tolerance was 2 × 10⁻¹¹ bits. The CPU
audit checked the recorded proposals, prices, stage totals and
paired decisions. It reused the actual timing observations.
Both development suites passed.


Use the [Makefile](Makefile), C++17 with AVX2 and F16C, the
recorded releases under `DATA` and a fresh `OUT`. Run
`make test preflight`, check and admit the setup, then
`make run verify`. Reserve the GPU for the timing rounds.
Full replay recompiles the kernel and reloads the
archived costs and decisions. The independent CPU checks use the
same clock observations. Repeating the timing on new hardware,
without batching, or with streaming generation could change the
ratios. These measurements cover one fixed bank size and give
no scaling estimate.
