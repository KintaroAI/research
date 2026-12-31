# F562 · Fast insertion by refreshing just the weights a query needs

[Plan](../tasks/00550-recsa-livepost.md) · [Checks](../tasks/00550-recsa-livepost.json)
· [Results](/home/user/data/research/llm-fundamentals/exp_00562/001_livepost/verified.json)
· [Timings](/home/user/data/research/llm-fundamentals/exp_00562/001_livepost/timings.json)
· [Index](../dev/recsa_livepost.cpp) · [Runner](../dev/recsa_livepost.py)
· [Benchmark](../dev/recsa_livepost_bench.py) · [Audit](../dev/audit562.py)
· Source `9744aa38` · `exp/00562`

**All checks passed.** Near 49,152 records, inserting a passage and
immediately looking one up took **589 µs on F478** and **555 µs on
F542**, down from about 9,500 µs in [F550](../00550-recsa-fastpost/README.md).
Just compiling the full refresh brought that cost to 1,689 and
1,659 µs. Moving the refresh to the limited set of terms in each query
cut another 65.08% and 66.55% respectively. All ranked lists, scores
and work counts agreed.

This measures one CPU posting index. It excludes the encoder, tree
search, passage reranking, transfers and forecasting.

## What made single inserts expensive?

The weight for a term seen in `d` of `n` records is
`log2((n + 1) / (d + 1))`. Adding a record changes the numerator
even for terms whose frequency stayed fixed. Keeping old weights
would change scores. Rebuilding a table with one weight for every
possible frequency on each insert would require **1,207,984,128**
logarithms over 49,152 consecutive single inserts into an empty bank.

* **Original** uses F550 unchanged, preparing the full weight table
  in Python before sending it to the native index.
* **Eager** evaluates that same table in C++ on every write.
* **Query** updates the counts and postings on every write. At lookup,
  it enumerates the matching clues in the 96 subwords and evaluates
  each required weight with the current counts. It overwrites every
  value the original scorer might read. Equal frequencies among
  different clues may be recomputed. The upper bound is 191
  evaluations for 96 subwords and 95 adjacent pairs.

Both new paths reserve space once for 49,153 weights in F550's
integer units. Query uses that table as scratch. It does not use
earlier queries to predict the required weights. Its lookups
must be serialized or given separate scratch buffers. All three
paths retain the same capped lists and use the original ranking
and tie rules.

## One insert followed by one lookup

Each bank has four windows of 128 arrivals ending at the listed
sizes. Use the first 512 queries in bank order, 128 per window.
Start each path from the same untimed prefix. Append one passage,
then query the updated bank. The table gives microseconds per stage,
taking the median total over six rounds and dividing by 256 operations
across the two banks. Each column uses its own median. Use one
warmup and all six orderings of the three methods.

| Panel | Ending records | Method | Insert µs | Lookup µs | Combined µs |
|---|---:|---|---:|---:|---:|
| F478 | 1,024 | Original | 197.7 | 111.6 | 309.0 |
| F478 | 1,024 | Eager | 42.9 | 114.6 | 157.5 |
| F478 | 1,024 | Query | 17.6 | 120.8 | 138.3 |
| F478 | 4,096 | Original | 753.2 | 175.7 | 928.8 |
| F478 | 4,096 | Eager | 113.2 | 178.4 | 291.4 |
| F478 | 4,096 | Query | 17.6 | 184.8 | 202.6 |
| F478 | 16,384 | Original | 2981.7 | 356.0 | 3337.8 |
| F478 | 16,384 | Eager | 390.1 | 357.2 | 747.3 |
| F478 | 16,384 | Query | 18.9 | 362.2 | 381.1 |
| F478 | 49,152 | Original | 8908.5 | 569.0 | 9476.8 |
| F478 | 49,152 | Eager | 1122.1 | 567.2 | 1689.2 |
| F478 | 49,152 | Query | 20.2 | 569.1 | 589.2 |
| F542 | 1,024 | Original | 198.1 | 116.1 | 314.4 |
| F542 | 1,024 | Eager | 43.3 | 119.2 | 162.4 |
| F542 | 1,024 | Query | 17.6 | 125.7 | 143.3 |
| F542 | 4,096 | Original | 757.9 | 180.6 | 938.4 |
| F542 | 4,096 | Eager | 114.0 | 183.0 | 297.0 |
| F542 | 4,096 | Query | 17.8 | 188.8 | 206.5 |
| F542 | 16,384 | Original | 3002.2 | 363.4 | 3367.0 |
| F542 | 16,384 | Eager | 391.0 | 362.2 | 753.0 |
| F542 | 16,384 | Query | 19.1 | 366.7 | 385.8 |
| F542 | 49,152 | Original | 8960.7 | 537.2 | 9497.3 |
| F542 | 49,152 | Eager | 1129.7 | 529.3 | 1658.6 |
| F542 | 49,152 | Query | 20.2 | 534.4 | 554.5 |

Decisions use median paired ratios at 49,152 only.

| Query compared with | Required | F478 | F542 |
|---|---:|---:|---:|
| Eager insertion | ≤10% | 1.81% | 1.79% |
| Eager lookup | ≤120% | 100.42% | 100.44% |
| Original combined | ≤50% | 6.22% | 5.85% |

The new method pays a small amount at lookup. At 1,024 records
lookup was 5.40% and 5.28% slower than Eager. Under this workload
the combined time was still smaller. Different ratios of reads to
writes can change that tradeoff. Original may resize the weight
table at the first single insert after a prefix. Comparing Query
with Eager controls for reserving this space.

## Growing all four banks

Begin empty. Insert each of 49,152 records individually and ask
one question after every 16 arrivals, in the original query order.
The table covers one chronological pass per bank, with the last
digit giving the bank index. Calls count weight evaluations across
all 3,072 queries. Times include returning query arrays to Python.
The final two columns show the single longest observed insertion
and its record count.

| Bank | Calls | Max per query | All inserts ms | All queries ms | Insert p50 µs | p99 µs | Max ms | Record |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4780 | 387,103 | 155 | 863.9 | 1247.8 | 16.11 | 31.41 | 4.9 | 17664 |
| 4781 | 387,055 | 155 | 914.6 | 1236.6 | 15.47 | 30.54 | 91.0 | 24175 |
| 5420 | 386,325 | 157 | 829.5 | 1225.4 | 15.56 | 31.0 | 2.2 | 17641 |
| 5421 | 386,347 | 157 | 831.8 | 1242.7 | 15.47 | 33.51 | 2.3 | 17719 |

Across the four banks Query evaluated **zero** weights on writes
and **1,546,830** on reads, averaging 125.88 per lookup. The peak
was 157, below the 191 bound. These are operation counts for a
different read frequency than the timing windows. Source availability
while growing was unrestricted. The test checks index equivalence.

The empty native index starts at 0.7503 MiB, mostly reserved scratch.
Its final allocation of 24.7501 MiB matches the cold F550 index.
This counts 8 MiB of term slots, 16 MiB of posting links, 786,448
bytes of weight space and the 80-byte native object. It excludes
the original text, letter flags, Python wrapper, query outputs and
transient allocation during resizing.

Geometric growth can still move storage during an individual insert.
One write in bank 4781 took **91 ms**. The other three peaks were
2.2–4.9 ms. The 91 ms sample is retained. We cannot assign the cause
from wall time alone. Deferring weights removes a quadratic sum of
refresh work under single inserts. These timings establish neither
a worst-case latency bound nor scalability beyond these bank sizes.

## Verification

Use the [Makefile](Makefile), the archived open inputs under `DATA`
and a fresh `OUT`. Run `make test preflight`, check admission, then
`make run verify`. This study used one CPU thread, an AMD EPYC 7702P
and g++ 13.3. The closed exam stayed sealed.

Synthetic controls included empty terms, ties, table
growth, repeated clues and an intentionally stale score after an
unrelated arrival. A first fixture assumed a random token never
appeared. The corrected test counts the actual terms in each
prefix. All three methods then matched Python at 32 live changing
prefixes per bank.

A fresh execution repeated the growing stream and the three timing
methods once per window, retaining the original times for verification.
Independent CPU replay reconstructed all 12,288 chronological queries
and all 2,048 distinct window observations, complete scores, counters,
final ordered postings, allocations and paired time ratios. The final
index also reproduced all 12,288 static F550 queries. Both development
suites passed.

**Next** time the combined tree and lexical search through the
actual reader. Include the cost of maintaining both indexes in the
choice of a serving strategy.
