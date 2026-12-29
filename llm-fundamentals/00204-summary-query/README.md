# F204 · Could the frozen reader find which states to reopen?

**Negative** · [Plan](../tasks/00192-summary-query.md)
· [Reader](../dev/summary_query.py) · [Tests](../dev/test_summary_query.py)
· [Independent recount](../dev/audit204.py) · Code `39bb6d3a` · `exp/00204`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00204/001_query/verified.json)

**The query chose enough detail for 16/128 strict pairs. Giving
the same four slots the correct address recovered 92.** With a
larger allowance, opening the first 64 positions recovered 87
while the query recovered 40. In this fixture, the first page
contains the earlier name in 120 stories. It is an unusually
strong positional control.

## Same compressed memory, different address

Use the [F200](../00200-summary-history/README.md) frozen Dense
1461 reader. Change the first mention of a name and cross the
two versions of the older states with both recent histories.
These histories already know something about the earlier text.
A strict win requires following both old names against **both**
recent prompts. Matched uses the consistent histories and Swapped
the conflicting ones. These tests are harder than the standard
two-continuation comparison. There are 128 paired stories with
256–511 intervening bytes, each shorter than 2K.

Store the first two layers' older states and an [Ordered root](../00198-summary-recursive/README.md)
for each group of 64. Decode the roots. Before any answer byte
is present, let the upper layers attend to these estimates and
the recent prompt. Commit a four-state address or an aligned
64-state page. Fetch just that span of original states, replace
its estimates and rerun the upper reader. Neither continuation
can change the selected address.

* Rise sums positive changes from the preceding 16 queries to
  the last one. Third uses only layer three. Mass uses the last
  query's attention and Past the previous mean. Except for Third,
  the query policies combine layers three and four.
* Early, Last and Random are position controls. Oracle is given
  the first mention. Raw reads the original full memory and
  Ordered uses decoded estimates throughout.

## Strict outcomes

Influence is the median signed effect of the old name on preference
in bits. Recent counts strict wins for the recent cue. Coverage
counts stories where the selected span contained the full first
name in all four crossings. Partial counts strict wins despite at
least one missed crossing.

| Method | Matched | Swapped | Strict | Recent | Influence | Coverage | Partial |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 95 | 94 | 94 | 0 | 7.972 | — | — |
| Ordered | 0 | 1 | 0 | 0 | 0.176 | — | — |
| Rise4 | 17 | 17 | 16 | 0 | 0.187 | 11 | 6 |
| Mass4 | 18 | 19 | 18 | 0 | 0.198 | 12 | 7 |
| Third4 | 0 | 1 | 0 | 0 | 0.18 | 0 | 0 |
| Past4 | 2 | 3 | 2 | 0 | 0.199 | 2 | 1 |
| Early4 | 12 | 10 | 10 | 0 | 0.418 | 32 | 0 |
| Last4 | 0 | 1 | 0 | 0 | 0.193 | 0 | 0 |
| Random4 | 1 | 2 | 1 | 0 | 0.19 | 1 | 0 |
| Oracle4 | 94 | 92 | 92 | 0 | 7.292 | 128 | 0 |
| Rise64 | 41 | 41 | 40 | 0 | 0.514 | 50 | 1 |
| Mass64 | 37 | 35 | 35 | 0 | 0.4 | 43 | 3 |
| Third64 | 30 | 28 | 28 | 0 | 0.4 | 35 | 2 |
| Past64 | 27 | 26 | 26 | 0 | 0.357 | 34 | 1 |
| Early64 | 88 | 87 | 87 | 0 | 7.272 | 120 | 0 |
| Last64 | 2 | 1 | 1 | 0 | 0.2 | 0 | 1 |
| Random64 | 28 | 26 | 26 | 0 | 0.402 | 39 | 1 |
| Oracle64 | 95 | 94 | 94 | 0 | 7.874 | 128 | 0 |

The primary Rise4 missed the required 74 strict pairs and 5.83
median bits. The complete earlier name was covered in 54 of 512
individual choices, in all four on just 11 stories. Six strict
wins survived partial coverage. The difference against Early4 was
4.69 percentage points [−3.13, 12.50], against Last4 12.50
[7.03, 18.75], Random4 11.72 [6.25, 17.97] and Past4 10.94
[6.25, 16.41]. Each interval uses 5,000 paired whole-story draws,
conditional on this one reader. The 64-state and other policies
are exploratory. No story straddled a 64-state page at its first name.

## Cost per prompt and crossing

Mean old length was 219 positions. The raw FP32 archive takes
224,256 bytes and the roots 3,504. Selective methods store both,
227,760 bytes. Including the two-byte address and roots, four
exact states require reading 7,602 bytes and 64 require 69,042.
Weights and recent states are excluded. Each read still expands
all 219 positions for the final dense reader.

| Partial cost | Rise, Mass or Past | Third | Position controls |
|---|---:|---:|---:|
| Selector projection MACs | 369,922,560 | 73,984,512 | 0 |
| Causal query pairs | 50,089.44 | 25,044.72 | 0 |
| Allocated query pairs | 51,177.44 | 25,588.72 | 0 |
| Provisional layer pairs | 300,774.09 | 0 | 0 |
| CPU signal bytes | 28,032 | 14,016 | 0 |

Query methods rank 216 contiguous spans of four or 3.42 pages on
average. Encoding and decoding add respectively 131.19M and 161.46M
projection MACs, plus 7,884 head pairs each. The batched test shares
intermediate work between policies. Its 1,024 lower sequences and
18,432 upper sequences of width 2,048 total 326,576,898,048 dense
head pairs and 65.15 trillion projection MACs, before the selector
and codecs. Saved `protocol` and per-method `cost` records separate
these. The final attention is dense. This tests an address signal,
with no claim of faster inference or subquadratic work.

## Checks

Admission recovered all three F200 controls. Suffix erasure left
pre-answer inputs unchanged. Six synthetic tests, the shared suite,
a fresh crossed join, separately normalized scores and the independent
address, cost and outcome audit passed. One start, previously explored
stories and a strong early-position bias. Next separate the quality
of the index from the selection rule by changing what the selector
sees while keeping the final reader and four exact slots fixed.

Use the F146 corpus, F157, F158, F190, F191, F194, F195, F198
and F200 archives on the 3090. Check admission before continuing.

```sh
work=$(mktemp -d)
make OUT="$work" CACHE=/tmp/tinystories-f146 test preflight
make OUT="$work" CACHE=/tmp/tinystories-f146 run verify audit
```
