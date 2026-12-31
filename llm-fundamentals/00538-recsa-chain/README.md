# F538 · The chronological link was worth keeping

**Following content missed. Keeping consecutive passages together
passed.** [Plan](../tasks/00526-recsa-chain.md) ·
[Checks](../tasks/00526-recsa-chain.json) ·
[Search](../dev/recsa_chain_index.py) · [Runner](../dev/recsa_chain.py) ·
[Tests](../dev/test_recsa_chain.py) · [CPU audit](../dev/audit538.py) ·
[Verified results](/home/user/data/research/llm-fundamentals/exp_00538/001_chain/verified.json)
· Source `57349790` · Tag `exp/00538`

**Searching with a combined key for two consecutive passages
identified 778 of 3,072 older sources.** Searching directly for the
first passage found 616. Using the best match for the second passage
to steer another search for the first found 455. All three spent
2,684 comparisons of 128 numbers per question.

## What information can the search use?

Take the two [F478](../00478-subword-lexbank/README.md) banks
with 49,152 records each. Each record has two consecutive halves
of 64 subwords, A and B. Skip 96 and show 96 as the question C.
Look for A using F370 Random's original frozen directions. A
distinct permutation of B prevents guessing the link by position.
Search both banks before checking where each story appeared.
Exactly one contains the source. Score that trial. These are
previously open stories and no next-word answers enter selection.

Two explicit controls retain additional information.
**Pointer** follows a known time link to A after finding B.
**Fold** adds the unit directions of A and B when the record
is written and stores their sum in FP16 as in [F439](../00439-subword-timefold/README.md).
That method uses both halves in one search. Keeping those links
requires knowing which events were consecutive at write time.

## Where a second lookup helped or hurt

| How A was chosen | Scores | Reached | Top eight | First | First when B right | First when B wrong |
|---|---:|---:|---:|---:|---:|---:|
| Half, direct | 1,342 | 1,411 | 1,014 | 571 | 187 | 384 |
| Wide, direct | 2,684 | 1,754 | 1,122 | 616 | 201 | 415 |
| Parallel, two layouts | 2,684 | 1,775 | 1,145 | 620 | 205 | 415 |
| Chain, question plus half a B direction | 2,684 | 1,359 | 903 | 455 | 209 | 246 |
| Only the B direction | 2,684 | 982 | 551 | 238 | 179 | 59 |
| Broken, displaced B direction | 2,684 | 1,007 | 701 | 378 | 124 | 254 |
| Pointer, known predecessor | 1,342 | 1,374 | 985 | 573 | 573 | 0 |
| Fold, combined key | 2,684 | 2,132 | 1,412 | **778** | 385 | 393 |
| Supplied correct B, diagnostic | 1,342 plus address | 1,731 | 1,332 | 799 | 209 | 590 |

The last two columns partition all trials by whether a separate
width-64 B search was right (573) or wrong (2,499). The correct
intermediate vector helped Chain relative to Half on the first
set by 22 net hits. On the second set the wrong intermediate
vector cost 138 hits. Supplying the right B almost doubled the
overall result of Chain. That comparison reveals how much this
particular update could gain from better first matches.

| Net first hits | Change and 95% interval | Gained / lost |
|---|---:|---:|
| Chain over Broken | +77 [42, 112] | 203 / 126 |
| Chain over Parallel | −165 [−198, −131] | 63 / 228 |
| Chain over Wide | −161 [−194, −128] | 57 / 218 |
| Fold over Wide | +162 [116, 209] | 362 / 200 |
| Fold over Pointer | +205 [158, 251] | 393 / 188 |

Both rules required 60 extra first choices and positive lower bounds
against every specified control. Intervals use 5,000 paired draws
within the two shards, seed 5382. A damaged control alone would
have led to the wrong practical conclusion for Chain.

## Budget and limits

F426's median partition builds 14 levels above groups of three.
Width 64 uses 1,150 internal and 192 leaf scores. Wide retains
145 through depth 12, then 146 and 144, spending 2,252 internal
and 432 leaf scores. Parallel uses both a five-round and a
two-round partition. It chooses from the combined evaluated leaves
using the original question. Chain normalizes the updated direction
and uses it throughout the second search. Every access uses actual
reached records rather than masking a scan.

Each 49,152-key FP16 index uses 12 MiB for leaf keys, just under
8 MiB for internal keys and .1875 MiB for the leaf ordering.
Chain and Parallel need extra structures. The four reference
trees took 16.2 and 15.4 seconds to build per bank in this CPU run.
Queries were batched. The chronology control pays for both encodings
before search. We measured address recovery here. Better addresses
can still make no difference to a later word, and these natural
questions do not necessarily require a second lookup.

With F478 present and a fresh OUT, run `make test preflight`,
then `make run verify` after admission. All 16 exhaustive anchors
and 255 of 256 self searches passed. Both development suites,
a fresh reconstruction and the CPU audit passed. The audit traced
every node from the saved indices, recomputed all scores, links
and costs and verified all counts and intervals.
