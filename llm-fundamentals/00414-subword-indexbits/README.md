# F414 · Four-bit search kept the prediction benefit of exact text

**Four and Two passed.** [Plan](../tasks/00402-subword-indexbits.md)
· [Gates](../tasks/00402-subword-indexbits.json)
· [Replay](../dev/subword_indexbits.py) · [Packing](../dev/indexbits_probe.py)
· [Tests](../dev/test_subword_indexbits.py) · [CPU audit](../dev/audit414.py)
· Source `565ab020` · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00414/001_indexbits/verified.json)

**Cutting the index to four bits per coordinate saved 74.30% of
index bytes.** With the same exact text in all conditions, the full
system went from 506 to 186 bytes per 64-subword record. The reader
saved .01929 bits per predicted subword over recent context alone,
compared with .01876 with full keys. Both estimates are close. This
test establishes retention of at least 80% of the gain. It does
not establish that rounding improves prediction.

## What changed in memory

Reuse [F386](../00386-subword-confirm/README.md)'s two fixed layouts,
each grouping 24,576 passages into 8,192 leaves of three. Change
only the stored coordinates of all 24,576 passage keys and 16,382
node summaries per bank. Queries stay FP16. For each vector of 128
coordinates, Four and Two normalize, clip at ±3/√128 and pack uniform
bins. Search sees the normalized bin midpoints rounded to FP16.
Full uses the original FP16 vectors.

Keep 64 branches at each level where possible, visiting 1,022 child
summaries and pricing 192 records by key. The two best matches each
supply 64 exact subwords. The frozen reader chooses the one that
best predicts the 96 visible subwords. The unchanged F386 rule
determines the starting weight on the chosen passage, 75% when
accepted and 6.25% otherwise. The remaining weight goes to the
recent-only view. Update after each observed subword and score 32
future subwords as in [F392](../00392-subword-donor/README.md).

Each of 3,840 open stories appears in both banks as a query. Only
one bank contains its original earlier passage. There is a gap of
96 subwords. Source identity and the future play no role in search.

| Key precision | Source among two / 3,840 | Chosen source | Winner changed / 7,680 | Accepted | Gate changed |
|---|---:|---:|---:|---:|---:|
| Full | 1,283 | 1,183 | 0 | 1,051 | 0 |
| Four | 1,278 | 1,184 | 1,078 | 1,057 | 128 |
| Two | 1,167 | 1,072 | 3,193 | 972 | 415 |

Changes compare the selected record and admission with Full.
A similar aggregate result can hide substantial changes in which
records get used.

| Key precision | Present, bits saved per ID | Missing, bits saved per ID | Present gain retained |
|---|---:|---:|---:|
| Full | .018757 | .002437 | 100% |
| Four | .019288 | .002411 | 102.83% |
| Two | .016263 | .001822 | 86.70% |

Paired 95% intervals use 5,000 story resamples with seed 4081.
For Four, coverage changed by −0.13 points [−0.60, +0.34].
The gain above 80% of Full was .004283 [.003483, .005168] bits.
For Two, coverage changed by −3.02 points [−3.93, −2.14].
Its margin was .001257 [.000213, .002294]. Both lower bounds
clear the five-point coverage tolerance and the zero margin.
Missing-source savings clear −.001 with lower bounds of .001779
and .001256 respectively. Two passed with a smaller margin.

## Account for the whole index

Each bank needs 40,958 vectors plus 98,304 bytes for the layout.
The 32-bit entries point directly into a bank of exact records.
[F408](../00408-subword-payload/README.md) checked lossless coding
and charged record lengths, offsets and a dictionary. This adds
1,862,911 or 1,862,686 bytes depending on the bank.

| Precision | Bytes per vector | Index bytes per bank | Index reduction | Total bytes per bank, first / second | Total reduction |
|---|---:|---:|---:|---:|---:|
| Full | 256 | 10,583,552 | 0% | 12,446,463 / 12,446,238 | 0% |
| Four | 64 | 2,719,616 | 74.30% | 4,582,527 / 4,582,302 | 63.18% |
| Two | 32 | 1,408,960 | 86.69% | 3,271,871 / 3,271,646 | 73.71% |

This measures serialized bytes. We unpacked all keys for evaluation
and used the equivalent original text in memory. The common model,
query, search workspace, experiment traces and corpus IDs used to
verify answers are excluded. This does not demonstrate a speedup,
a reduction in peak RAM, or robustness to a growing bank. The
reader, grouping and open panel are reused. Try Four on a rolling
bank with index maintenance and actual elapsed time charged.

## Reproduce

Use F408 and its verified dependencies on GPU 1. Choose a fresh
`OUT` and run `make test preflight`, then `make run verify` after
admission. Preflight matched 32 original routes and reads per bank,
checked opening every leaf against an exhaustive scan on 16 queries,
and checked ties, packing and thresholds. Full matched all 7,680
original searches, choices and costs. Fresh-process inference
matched every stored array. The CPU audit separately checked the
packed coordinates, byte counts, choices, probability mixtures,
paired intervals and decisions. No model trained. No closed data.
