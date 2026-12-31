# F479 · Eight fixed tags in a growing archive

**Budget and utility passed at 65,536. Scale failed at 524,288.**
[Plan](../tasks/00467-subword-budgetpost.md) · [Checks](../tasks/00467-subword-budgetpost.json)
· [Posting lists](../dev/posting_budget.py) · [Runner](../dev/subword_budgetpost.py)
· [Scores](../dev/posting_scores.py) · [Tests](../dev/test_subword_budgetpost.py)
· [Independent audit](../dev/audit479.py) · Source `bd7d0db2` · `exp/00479`

**At 65,536 records, 512 posting visits and a second look at the
reached records recovered 402 correct shortlists versus 408 for
exhaustive lookup. At 524,288 the same budget rule gave 136 versus
221.** Exhaustive lookup itself fell from 67.1% to 14.4% as
distractors accumulated. Giving the search more work cannot
by itself fix that loss of specificity.

## Which records did we lose?

Keep [F471](../00471-subword-tags/README.md)'s 1,536 questions,
32 observed subwords, eight rare IDs per record and fixed frequency
table. Encode no answer text in the query. Each question has one
source in one of two banks. Add disjoint nested samples of real
64-ID training windows, rejecting exact copies of any source or
visible question. Shuffle each expanded bank and carry the
addresses with it. The same query runs again against the opposite
bank, where it has no source. Longer banks may contain other
useful passages. These are address scores against one labeled source.

Rescore reads shorter lists first with a cap of 32 times the
ceiling of log₂ of bank size. It scores every reached record with
all eight tags. Full reads all postings of all visible letter-bearing
IDs and adds the weight of each distinct match. The true source
shared at least one tag for 1,221 questions at every size.

| Records per bank | Cap | Reached | Full first | Rescore first | Full top 8 | Rescore top 8 | Kept | Lost | Added |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 320 | 1,221 | 564 | 564 | 1,030 | 1,030 | 1,030 | 0 | 0 |
| 8,192 | 416 | 1,220 | 360 | 360 | 646 | 646 | 646 | 0 | 0 |
| 65,536 | 512 | 861 | 198 | 200 | 408 | 402 | 382 | 26 | 20 |
| 524,288 | 608 | 290 | 109 | 71 | 221 | 136 | 107 | 114 | 29 |

At 65,536 Rescore retained 93.6% of individual Full hits and
98.5% by count. Absolute coverage was 26.17% [24.02%, 28.39%].
The paired advantage over 90% of Full was 2.27 percentage points
[1.41, 3.12]. At 524,288 that difference was −4.10 [−5.46, −2.71]
and individual retention was only 48.4%. Paired 95% bootstrap
intervals over 5,000 query draws stratified by bank. The two bank
contents and the repeated open questions remain fixed.

## Where does the work go?

| Records | Equal shares | Short lists | Short plus rescore | Long plus rescore | 4× cap, short plus rescore |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 1,031 | 1,030 | 1,030 | 1,030 | 1,030 |
| 8,192 | 563 | 643 | 646 | 646 | 646 |
| 65,536 | 140 | 262 | 402 | 168 | 408 |
| 524,288 | 16 | 24 | 136 | 20 | 224 |

These are top-eight hits. At the largest size the wider search
retained 202, lost 19 and added 22. Removing competing records
can promote a correct source that Full would have ranked lower.
The wider cap is a secondary comparison.

| Records | Full visits | Rescore visits | Unique | Extra tag reads | Absent visits | Absent tag reads | Address bytes per bank |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 42.23 | 42.23 | 39.50 | 316 | 40.98 | 311 | 89,156 |
| 8,192 | 287.77 | 285.02 | 270.76 | 2,166 | 284.80 | 2,168 | 433,220 |
| 65,536 | 2,227.74 | 511.74 | 502.06 | 4,016 | 511.73 | 4,017 | 3,185,732 |
| 524,288 | 17,848.20 | 608.00 | 600.70 | 4,806 | 608.00 | 4,805 | 25,205,828 |

Means per query. Full averaged 2,226.77 and 17,849.21 visits with
the source absent at the two largest sizes. At 65,536 the 4.35×
reduction concerns list visits alone. The extra tag probes can
exceed the number of saved visits. The wider search at 524,288
read 2,431 postings and 19,120 extra tags on average with a source.
No speed or next-token improvement is established.

Each bank uses 16 tag bytes and 32 posting bytes per record, plus
40,004 pointer bytes. Add 90,000 shared bytes for weights and
eligibility. Messages are separate. At 524,288 reusable scratch
is 4,718,592 bytes, including one accumulator per record cleared
only at touched positions. Per-query arrays scale with the visit
limit. Build and verification require additional space. The two
largest bank pairs had 2 and 3, then 22 and 34 duplicate sets
beyond the first copy. Both smaller sizes had zero.

## Verification

From [Makefile](Makefile) with F257, F471 and a fresh OUT run
`make test preflight`, inspect the evidence, then `make run verify`.
The five unlimited traversals matched the original F471 lists.
Fresh replay rebuilt each index and all results. A separate CPU
implementation independently selected distractors and tags, sorted
every candidate list, and checked all 159,744 ordered shortlists,
probes, margins and gates. No training or closed exam. See
`~/data/research/llm-fundamentals/exp_00479/001_budgetpost/`.
