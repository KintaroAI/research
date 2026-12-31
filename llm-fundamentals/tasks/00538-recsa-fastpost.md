# F550 · Can faster lookup preserve every retrieved passage?

[F546](../00546-recsa-sharedprice/README.md) reduced reader time by
50.91% and still spent about 95% of total time in search. Optimize
the implementation under exactly the existing search rule. Keep the
downstream [F544](../00544-recsa-pointer/README.md) and F546 readers
frozen. Compare time on the original F478 RareKeys stories and the
disjoint F542 stories in [F549](../00549-recsa-repeatread/README.md).
Both are open. Keep the closed exam sealed.

## Preserve the work

Use one CPU thread for lookup and insert and the original frozen GPU
encoder. Keep exactly the distinct letter-bearing subword and adjacent
pair events, document frequencies, first 16 posting addresses per
event, up to 16 selected clues and 256 visits per question. Use the
same deterministic fallback, weighted lexical sum over all shared
events and stable smaller-address tie breaks. Keep a fixed 16-slot cap
while growing to the full capacity. First select the strongest lexical
match and then use the original folded key to select the second
candidate out of the next 15. Never persist query-specific results.

Implement a native CPU alternative storing keys, counts and posting
links in arrays. Score each reached record directly from the original
128 IDs. No per-record event sets, precomputed query by record scores,
sparser candidate budget or changes to the F370 encoder. Count the
shared original text and frozen keys separately. Use the same binary64
term weights as Python and require the same rounded score.

## Qualification, full validation and growth

Test duplicates, ties, empty postings, frequency changes, all 16 slots,
forced collisions, reallocation and a damaged posting. Exercise three
prefix sizes and compare the complete ordered candidate arrays,
scores, visit and evidence counts and final selections to the
original Python path. Check at least 32 live questions per bank in
both open panels. Confirm the real reader can reproduce the archived
scores. Stop on any discrepancy.

For each of the four banks separately measure a cold construction
from 49,152 records. Also start empty and add the first 24,576,
then 12,288, then the last 12,288. Use the original Python builder
for cold construction. Adapt its exact insertion loop to keep its
dictionaries during growth. Verify frequencies and every posting
against the cold build. At each prefix compare real ordered query
results on the timing sample. Include setup of any scoring lookup
tables when measuring growth. Time lexical index work from available
subword IDs, excluding common encoder and reader loading. Report
separate F370 full-bank key construction and storage.

Count bytes allocated for the native index, including spare capacity,
and measure Python dictionaries, lists and unique integers including
frequency maps. State the limits of allocator accounting. Keep cold
and growth times and final storage separate from query time.

Verify all 12,288 bank questions against Python, including complete
ordered lexically scored candidates, work counters, both final IDs,
selected record inputs and both key similarities. Require every
forecast input to match the appropriate F546 or F549 deployment.
Check actual costs on the timed subset, including Shared, Pointer
and Three. Forecast equivalence beyond the timed subset follows
from identical inputs to frozen deterministic readers. Rebuild in
a fresh process and audit scores, counts, decisions and times on CPU.

## Timings and decision

Use a dedicated 4090. Use the same 64 questions per bank as F546
on F478, and sample another 64 per bank without replacement on
F542 with seed 5501. Reuse identical sampled questions across readers.
Warm all paths. Rotate over six rounds of Recent, Python Shared,
native Shared, Python Pointer, native Pointer and native Three.
Include query encoding, native or Python lookup, key reranking, all
transfers and complete downstream scoring. Each reader scores
32 target subwords after the same 96-subword prompt. Report
synchronized search, reader and total time. Compare median ratios
of paired times. Exclude bank construction and compilation.
These are batch throughput measurements.

Require exact agreement on all candidate outputs and read inputs.
For **each panel** require native Shared to cost at most 25% of
Python Shared search time, at most 50% of total time and beat
Python Shared on total time in at least five of six rounds.
Require no larger final posting allocation than Python on every
bank for both construction paths. Report cold and incremental
write time and Pointer separately. A timing or allocation miss
is negative. Invalid inputs or different search results block
speed claims. Avoid projecting these ratios to other bank sizes.
