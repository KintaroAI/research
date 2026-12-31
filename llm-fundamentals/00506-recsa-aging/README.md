# F506 · Give each occupied scale a fixed weight

**The weighting change passed at both widths. The test for useful distance failed.**
[Plan](../tasks/00494-recsa-aging.md) · [Checks](../tasks/00494-recsa-aging.json)
· [Attention](../dev/recsa_bands.py) · [Runner](../dev/recsa_aging.py)
· [Fixtures](../dev/test_recsa_aging.py) · [CPU audit](../dev/audit506.py)
· Source `e21d81c7` · Tag `exp/00506`
· [Data](/home/user/data/research/llm-fundamentals/exp_00506/001_aging/verified.json)

At 16K, Age4 cost **2.11791 bits per subword**, retained **77 of
78** original name answers and solved six additional cases.
Local4 alone retained 76 and solved eight others. All six readers
missed all 128 interruptions.

## Change a prior while keeping the old tree

Freeze DenseLong as in [F505](../00505-recsa-frontier/README.md).
Keep every visible ID in the current block of 128, plus the
previous one or four blocks. Partition the remaining prefix into
complete subtrees in descending powers of two. Store 16 averages
of consecutive groups per subtree using rotated keys and unrotated
values. A query can attend to these averages. It cannot automatically
reopen the original IDs.

For **Both**, limit total prior weight of the old part to 3,840
words, preserving relative sizes. For **Age**, give each summary
weight eight before dot products. One completed block and a subtree
containing 64 blocks each then have total weight 128. Both rules
rotate each old mean so its apparent center trails the current block
by at most 3,840. Centers may coincide. Local omits the old part.

## Compare each width separately

| Reader | 16K bits | 65K bits | Intact /128 | Same as Dense /78 |
|---|---:|---:|---:|---:|
| Matched 4K reset | 2.14265 | 2.09098 | 78 | 78 |
| Local1 | 2.14304 | 2.09089 | 74 | 65 |
| Both1 | 2.22352 | 2.18795 | 65 | 64 |
| Age1 | 2.12750 | 2.08050 | 69 | 66 |
| Local4 | 2.12202 | 2.07345 | 84 | 76 |
| Both4 | 2.22824 | 2.20140 | 72 | 71 |
| Age4 | 2.11791 | 2.07405 | 83 | 77 |

Age1 saved .09602 [.08648, .10555] bits over Both1 and kept
64/65 of **its** wins. Age4 saved .11033 [.10121, .11969]
over Both4 and kept 71/72. Those are the two mechanism tests.
Against the 4K reference, only Age4 and Local4 passed all three
preservation criteria. Age4's extra loss was −.02474 [−.03168,
−.01787] and extra first-choice error −.00405 [−.00711, −.00112].

Against Local4 the Age4 intact gain was −1 [−5, 2], missing
the required five. It saved .00411 bits at 16K and cost .00061
extra at 65K. Each ordinary endpoint scores the final 512
predictions. There were 28 windows at 16K and only seven at
65K. Use the latter as a secondary check. Intervals are paired
percentiles over windows or whole stories with 5,000 draws.

## Cost and verification

Padded attention scores per query per head are 368 at 16K and 400
at 65K for the narrow tree, 752 and 784 for the wide tree. Each
doubling adds 16 slots. Local uses 256 or 640 at both lengths.
This is O(n log n) attention work for fixed block and band sizes.
We did not benchmark wall time.

Run `make test preflight run verify CACHE=/path/to/cache OUT=/fresh/directory`
with the listed dependencies. The original narrow controls, direct
aggregation, prefix coverage and causal edits passed. A fresh replay,
independent CPU audit and both development suites passed.
[F509](../00509-recsa-donor/README.md) swaps histories to test
what the small gain over Local4 measures. [F510](../00510-recsa-reopen/README.md)
tests an externally supplied location for a distant detail.
