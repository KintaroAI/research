# F557 · Found can choose passages without storing their half keys

[Plan](../tasks/00545-recsa-liverank.md) · [Checks](../tasks/00545-recsa-liverank.json)
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00557/001_liverank/verified.json)
· [Times](/home/user/data/research/llm-fundamentals/exp_00557/001_liverank/timings.json)
· [Selector](../dev/recsa_liverank_select.py)
· [Timing](../dev/recsa_liverank_timing.py) · [CPU audit](../dev/audit557.py)
· Source `6d9d4619` · `exp/00557`

**Passed on both panels.** Recomputing vectors for just the 16
shortlisted passages preserved Found's decisions while avoiding
**24 MiB of extra storage per bank**. It cost **4.25% and 4.36%**
more than retaining those vectors with the Shared reader. The
predefined comparison was against the simpler Exact cosine rule.
Recomputed took **11.21% and 11.50%** longer, below the 25% limit.
This full path still took over ten times as long as using recent
text alone.

The selector saw the same 16 candidates on **12,288 lookups**.
Storing and recomputing the half keys gave identical selections
and per-target costs. The two methods therefore preserved the
prediction gains in [F551](../00551-recsa-finalists/README.md)
and [F553](../00553-recsa-streamrank/README.md).

## What changed?

[F550](../00550-recsa-fastpost/README.md) uses an inverted index
over rare subwords and adjacent pairs. Each question supplies
96 subwords. The index checks up to 16 clues with 16 posting
addresses apiece, then orders candidates by weighted overlap.
It keeps the top 16 for a second decision.

* **Original** takes the lexical winner and the strongest folded
  key among the remaining 15.
* **Exact** uses the two highest FP64 cosine similarities among
  those same 16 folded keys.
* **Found** uses [F548](../00548-recsa-admitted/README.md)'s
  frozen 705-parameter model on four cosine scores and 16 term
  features for each of those passages. It requires both halves
  of the folded key. Cached reads them from storage. Recomputed
  encodes both halves of the 16 finalists at query time.

Each folded key sums unit vectors obtained from the two 64-subword
halves with [F370](../00370-subword-offset/README.md)'s frozen
encoder. The four similarities compare the query with the whole
key and each half, and compare the halves with each other. The
term features count exact, repeated and rarity-weighted matches
of subwords and adjacent pairs. Neither candidate rank nor record
address enters Found. Ties in Exact and Found favor the earlier slot.

Use both 49,152-passage banks on each set of 3,072 stories.
Each story's first 128 subwords are present in one bank and
missing in the other. Hide 96 subwords after that earlier passage,
show 96 and score 32 next-subword predictions. Each true answer
becomes available for later predictions. The resumption time is
given.

Shared weights three causal forecasts by their performance on the
visible prompt, then updates the mixture after each true answer.
Pointer can copy from the two passages alongside the recent
forecast. Both readers receive the original pair similarities.
They see neither Found scores nor availability labels.

## Predictions

Savings are bits per subword over the prompt alone, averaging
present and missing equally. Intervals are the original paired
95% intervals from F551 and F553. These are replays of those
stories. Pointer's advantage over Exact remained uncertain on F542.

| Panel | Reader | Original | Exact | Found either way | Found over Exact [95%] |
|---|---|---:|---:|---:|---:|
| F478 | Shared | .021883 | .023129 | .024440 | .001311 [.000554, .002080] |
| F542 | Shared | .020858 | .021549 | .022812 | .001262 [.000318, .002298] |
| F478 | Pointer | .014728 | .014869 | .016492 | .001623 [.000937, .002377] |
| F542 | Pointer | .011913 | .012227 | .013139 | .000911 [−.000514, .002121] |

Shared with Found still made 2,023 and 2,065 of 3,072
source-missing continuations more expensive than Recent in F478
and F542 respectively. The average benefit hides those losses.

## Measurement through the final forecast

Use F550's same 64 questions per bank, seeds 5461 and 5501.
One warmup and nine rotating rounds cover all paths. Each
measurement includes two batches of 64 questions. The table
gives medians in milliseconds and ranges for totals. Ratios
are medians of paired total times. The Exact column compares
each method with Exact using the same reader, with Recent
compared to Exact Shared.

Search includes live F370 query encoding, CPU lookup and transfer.
Rank covers gathering, encoding any required halves, computing
features, choosing the two passages and calculating their cosines.
Reader covers all downstream scoring including the 32 answers.
Synchronize at each boundary. Exclude initialization, compilation
and bank construction.

| Panel | Method | Search | Rank | Reader | Total [range] | / Exact | / Recent |
|---|---|---:|---:|---:|---:|---:|---:|
| F478 | Recent | 0.0 | 0.0 | 14.3 | 14.3 [14.2, 15.6] | 0.1055 | 1.00 |
| F478 | Original Shared | 68.7 | 1.4 | 65.1 | 135.2 [134.1, 139.1] | 0.9957 | 9.48 |
| F478 | Exact Shared | 68.1 | 1.7 | 65.3 | 135.2 [134.5, 137.3] | 1.0000 | 9.48 |
| F478 | Cached Shared | 68.2 | 10.8 | 64.9 | 143.7 [143.3, 145.4] | 1.0658 | 10.06 |
| F478 | Recomputed Shared | 68.2 | 17.0 | 64.9 | 150.1 [149.7, 151.4] | 1.1121 | 10.54 |
| F478 | Original Pointer | 68.3 | 1.3 | 19.2 | 88.8 [88.4, 94.7] | 1.0014 | 6.24 |
| F478 | Exact Pointer | 68.2 | 1.7 | 19.3 | 89.1 [88.7, 90.4] | 1.0000 | 6.24 |
| F478 | Cached Pointer | 68.4 | 10.7 | 19.1 | 98.2 [97.6, 99.6] | 1.0974 | 6.87 |
| F478 | Recomputed Pointer | 68.1 | 16.9 | 18.9 | 103.8 [103.5, 109.7] | 1.1663 | 7.29 |
| F542 | Recent | 0.0 | 0.0 | 14.3 | 14.3 [14.2, 14.4] | 0.1069 | 1.00 |
| F542 | Original Shared | 66.9 | 1.4 | 64.8 | 133.2 [132.9, 134.1] | 0.9989 | 9.35 |
| F542 | Exact Shared | 66.5 | 1.7 | 65.2 | 133.3 [133.0, 134.5] | 1.0000 | 9.35 |
| F542 | Cached Shared | 67.0 | 10.6 | 65.0 | 142.5 [141.8, 144.0] | 1.0700 | 10.01 |
| F542 | Recomputed Shared | 66.9 | 17.0 | 64.8 | 148.6 [146.3, 149.9] | 1.1150 | 10.43 |
| F542 | Original Pointer | 66.6 | 1.3 | 19.0 | 86.9 [86.7, 89.0] | 0.9939 | 6.09 |
| F542 | Exact Pointer | 66.9 | 1.7 | 19.2 | 87.7 [87.3, 88.8] | 1.0000 | 6.15 |
| F542 | Cached Pointer | 67.1 | 10.6 | 19.1 | 96.8 [96.3, 99.6] | 1.1037 | 6.80 |
| F542 | Recomputed Pointer | 66.8 | 16.9 | 18.9 | 102.6 [102.4, 103.1] | 1.1680 | 7.20 |

For Shared the median paired cost of reconstructing the 16 pairs
of half keys was 6.13 and 6.22 additional milliseconds per 128
questions compared with using stored halves. The same comparison
for Pointer was 5.68 and 5.72 ms. Even without this extra work,
Found needs term features, four similarities and the trained
scorer on each candidate. With cached halves, Shared still took
6.58% and 7.00% longer than Exact.

The extra time for Found is larger as a fraction of the faster
Pointer path. Recomputed with Pointer took 16.63% and 16.80%
longer than Exact with Pointer. Only Shared was part of the
timing decision.

## Work and storage

Per full bank the native posting index takes 24.76 MiB. Raw
records and folded keys each take 12 MiB. Cached additionally
stores two 128-element FP16 vectors per record, **24 MiB**.
This makes 72.76 MiB for Cached and 48.76 MiB for Recomputed
and Exact. These are per-method container and array sizes.
The benchmark holds both variants for comparison. Figures exclude
model weights, transient buffers, process overhead and peak memory.

A Found comparison uses 4 KiB of original records, 4 KiB of
folded keys and 8 KiB of half keys per question. These are logical
inputs before conversion and temporary GPU copies. Recomputed adds
32 F370 encodings at 64 subwords each, **2,048 positions**. It
gathers only the finalists and performs no deduplication across
questions. Each batch of 64 asks for 1,024 left and 1,024 right
halves. F370 pads queries to the original 512-row batch. Found
uses the frozen normalization and step 3,072 checkpoint.

Shared still uses 637 hidden positions and 352 vocabulary
projections per question, including the price of visible words.
Pointer uses 127 and 32 plus its copy head. Single-token
generation, continuous triggers, write latency and other memory
sizes remain untested here.

## Verification

Use the [Makefile](Makefile) with a clean `OUT`, the pinned archives
under `DATA`, a C++17 compiler and an RTX 4090. Run `make test preflight`,
check the setup and admission, then `make run verify`. One CPU
thread handles retrieval. GPU compute was exclusive during timing.
The benchmark checks for other compute users before and after each
round. All weights stayed frozen and the closed exam stayed sealed.

Qualification included 32 questions per bank. We verified archived
features, choices and forecasts. Rotating the candidate texts while
holding keys fixed changed overlap features and selections. Mutating
future answers left earlier predictions intact. The boundary tests
included a tie in the last slots and the 1.25 time threshold.

Across all questions, full ordered lists, scores and work matched
F550. Cached and recomputed halves, features, selections and
forecasts were identical. The largest difference against an original per-target
cost was 4.61 × 10⁻¹⁵ bits, below the 2 × 10⁻¹¹ limit. All timing
batches reproduced the full run's corresponding costs exactly.
A fresh process reconstructed all routes and forecasts from the
frozen models. Independent CPU checks reproduced the rankings from
stored features, compared costs to both outcome archives and checked
the measured timings, allocations, decisions and any roundoff on
shorter batches. Both development suites passed.

**Next** test frequent updates. F550 refreshes an entire table of
frequency weights at each batch insert. Compute just the current
weights needed by a query and check the same candidates at growing
bank sizes.
