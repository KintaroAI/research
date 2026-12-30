# F426 · Can we build the same useful tree at a quarter of the cost?

**Batch passed. Two missed the speed threshold.** · [Plan](../tasks/00414-subword-indexbatch.md)
· [Gates](../tasks/00414-subword-indexbatch.json)
· [Builder](../dev/indexbatch_tree.py)
· [Benchmark](../dev/subword_indexbatch.py)
· [Scoring](../dev/indexbatch_probe.py)
· [Tests](../dev/test_subword_indexbatch.py)
· [CPU audit](../dev/audit426.py) · Source `a718a947` · `exp/00426`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00426/001_indexbatch/verified.json)
· [Timed trials](/home/user/data/research/llm-fundamentals/exp_00426/001_indexbatch/timings.json)

**Keep all five refinements and batch the splits at each depth.**
This gave the same placement, search paths and exact paired
probabilities as the original similarity tree on all 576 examples.
The median paired speedup was **24.1× for construction and 4.60×
end to end**. Time ordering alone was 62 ms quicker overall on
these two banks but won 21 fewer older name pairs.

## What changed

[F421](../00421-subword-timeread/README.md) found that a retrieved
passage often made an effective starting point for reading back in
time. Most of the cost came from building the similarity index. Keep
the original two banks of 24,576 passages, the frozen key encoder and
reader, and the same earlier-name test. Change only how the index is
constructed.

* **Grouped** repeats [F339](../00339-subword-indexscale/README.md)'s
  balanced split. Normalize the keys. Start each split with a key far
  from the group mean and one far from the first key. Project along
  their difference and split in half. Repeat with normalized half
  means for five projections in all. Keep physical order for ties.
* **Host** and **Batch** replace 8,191 serial NumPy partitions with
  13 batched levels in PyTorch. Host uses CPU, Batch GPU. Each group
  has independent keys and centers. Use FP64 split arithmetic and the
  original CPU code for FP16 summaries and search.
* **Two** reduces Batch to two projections per split. **Time** uses
  arrival order alone with the same search width.

Each query uses only the final 96 subwords. Score 1,022 summaries
and 192 records. Price two finalists by predicting the observed
suffix. Read the winner and its two predecessors, then mix with
the recent 160 subwords using F421's acceptance rule. The full
logical reader cost is 1,368 positions per prediction.

Freeze retrieval, choice and acceptance before testing both versions
of each spelling. A win requires a strict preference for the correct
next name in both versions. Only the retrieved view can expose the
older edit, 160–287 subwords back. The near edit is 96–159 back.

## Timed work

One warm-up per method, then five rounds rotating the order, once
in each position. These are synchronized wall seconds on an RTX
4090 with two PyTorch CPU threads and one OpenBLAS thread. Build
includes key encoding, layout, transfers and summary construction.
Total also includes query projection, search, pricing, acceptance,
fetch, both final views and mixing. Compute retrieval and prices
once per pair, both final views for both spellings. Exclude source
preparation, verification, controls and disk I/O.

Medians across five rounds, each summing both banks. Search
here counts tree traversal and ranking. Price includes the
reference and acceptance. The last two columns are medians of
paired time ratios to Grouped. Each component is summarized
separately, so medians need not add up.

| Method | Encode | Layout | Build | Search | Price | Total | Build ratio | Total ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Grouped | 0.0904 | 5.4871 | 5.5797 | 0.2262 | 0.6881 | 6.8308 | 100.00% | 100.00% |
| Time | 0.0891 | 0.0763 | 0.1645 | 0.2292 | 0.6882 | 1.4273 | 2.95% | 20.77% |
| Host | 0.0906 | 2.1305 | 2.2209 | 0.2289 | 0.6871 | 3.4799 | 39.97% | 51.03% |
| Batch | 0.0937 | 0.1385 | 0.2315 | 0.2286 | 0.6849 | 1.4893 | 4.15% | 21.74% |
| Two | 0.0913 | 0.1154 | 0.2076 | 0.2282 | 0.6844 | 1.4656 | 3.70% | 21.43% |

Build / total seconds by measured round, with first method
rotating down the order above.

| Round | Grouped | Time | Host | Batch | Two |
|---|---:|---:|---:|---:|---:|
| 1 | 5.6206 / 6.8827 | 0.1647 / 1.4276 | 2.3731 / 3.6328 | 0.2315 / 1.4917 | 0.2076 / 1.4685 |
| 2 | 5.5730 / 6.8308 | 0.1678 / 1.4279 | 2.4244 / 3.6842 | 0.2340 / 1.4893 | 0.2095 / 1.4636 |
| 3 | 5.5815 / 6.8288 | 0.1633 / 1.4105 | 2.1574 / 3.4282 | 0.2386 / 1.5117 | 0.2064 / 1.4667 |
| 4 | 5.5567 / 6.8198 | 0.1645 / 1.4273 | 2.2209 / 3.4799 | 0.2307 / 1.4767 | 0.2037 / 1.4502 |
| 5 | 5.5797 / 6.8378 | 0.1645 / 1.4202 | 2.1446 / 3.3987 | 0.2303 / 1.4869 | 0.2115 / 1.4656 |

Batch beat both limits in all five rounds, against a requirement
of four. The limits were 25% of Grouped's construction time and
50% of total time. Host showed that CPU batching alone made the
build 2.50× faster, though this control also changes numerical
libraries and thread use. GPU batching brought construction near
the cost of a time index. Pricing two candidates and their
reference now takes about 46% of Batch's total time.

Two needed at least 20% lower build time than Batch in the median
and in four rounds. It saved a median **10.49%**, clearing 20%
in zero rounds. The unchanged encoding and summary work limits
the payoff from fewer projections.

## Retrieval and prediction

Pooled older counts out of 384, except the final two columns.
Priced counts the actual edited record among the two finalists.
Story means the chosen passage came from anywhere in the right
story. Reached includes the two chronological predecessors.
Shared counts the same 71 older wins as Grouped. Retained counts
the same 175 nearby wins from the recent view alone.

| Method | Priced | Story | Reached | Wins | Shared / 71 | Retained / 175 |
|---|---:|---:|---:|---:|---:|---:|
| Grouped, Host, Batch | 14 | 138 | 135 | 71 | 71 | 173 |
| Time | 19 | 96 | 95 | 50 | 28 | 172 |
| Two | 20 | 131 | 130 | 73 | 55 | 172 |

By bank and distance, each cell gives **story / reached / wins**.
There are 128 cases per distance in F400 and 64 per distance in
F413. Near wins can come directly from the recent view.

| Bank | Method | 96–159 | 160–223 | 224–287 |
|---|---|---:|---:|---:|
| F400 | Grouped, Host, Batch | 10 / 10 / 115 | 44 / 42 / 25 | 53 / 53 / 23 |
| F400 | Time | 4 / 4 / 113 | 26 / 26 / 16 | 38 / 38 / 18 |
| F400 | Two | 9 / 9 / 114 | 43 / 42 / 26 | 49 / 49 / 24 |
| F413 | Grouped, Host, Batch | 4 / 3 / 59 | 21 / 20 / 15 | 20 / 20 / 8 |
| F413 | Time | 0 / 0 / 59 | 12 / 11 / 5 | 20 / 20 / 11 |
| F413 | Two | 3 / 2 / 59 | 19 / 19 / 13 | 20 / 20 / 10 |

Relative to Grouped, Two changed all 576 search paths, 327
finalist pairs and their price inputs, 227 chosen passages, 50
acceptance decisions and 235 paired probability matrices. Time
changed 576 paths, 547 finalist pairs, 470 chosen passages, 114
acceptances and 478 matrices. Host and Batch changed zero of each.

Two gained 18 older wins and lost 16. Its +0.52 percentage point
difference has a paired 95% interval of −2.60 to +3.39. It met
the secondary quality requirements of at least 64 older wins,
167 retained near wins and a lower bound above −3 points. Time's
difference was −5.47 points with interval −9.64 to −1.56.
Resample 5,000 times within bank and older band, keeping methods
paired, seed 4261. The differing identities matter even when
the aggregate looks very close.

## Limits

Each bank stores 13,827,840 bytes of text, two padding records,
FP16 keys and summaries, 32-bit leaf IDs and the physical-to-time
map. This excludes weights and temporary work areas. Peak extra
PyTorch GPU allocation during placement was 120.79 MiB for Batch,
120.77 MiB for Two and zero for the CPU builders. The setup keeps
both the corpus and its physical reordering in host memory and
adds 128 repeated query rows per bank for projection alone to
match F421's batch shape. Only the original queries reach search.

Batching parallelizes the same comparisons. The implementation
still sorts at each level. These elapsed times characterize this
hardware, code and batch size. They establish no new asymptotic
bound or speedup for ordinary Transformer attention.

The same two banks and eight recurring name pairs appear throughout
these trials. Timing repetitions do not supply new examples. These
tests address retaining old decisions on rebuilt static banks. They
leave incremental updates, changes in model weights, average text
prediction and scaling to longer histories untested.

The next cost experiment should isolate pricing. Keep the Batch
placements and both finalist lists fixed. Measure how many strict
wins and recent successes survive when only uncertain choices pay
for a second full price, charging the uncertainty test itself.

## Reproduce

Run [the Makefile](Makefile) with the verified F421 data and its
dependencies in `DATA`. Use a fresh `OUT` directory and GPU 1 in
PCI bus order. Use `make test preflight` and check the registered
gates before `make run verify`. No training or closed exam access.

Four tests passed. Setup recovered every original context from the
known last passage. Unrelated predecessors made older versions
indistinguishable. Both reference methods matched F421. Ties,
class separation and random layouts passed on both devices. Every
builder recovered the exhaustive ranking on 16 real queries.
Verification replays all predictions from scratch. It uses the
original time ledger to check ratios and decisions. The separate
CPU audit reconstructs both partition counts, traversal, pricing,
predecessors, mixtures, wins and paired intervals.
