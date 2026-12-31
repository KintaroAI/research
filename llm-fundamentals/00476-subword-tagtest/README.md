# F476 · Eight rare subwords helped retrieval but missed the trust target

**Benefit confirmed. Missing-source risk failed.**
[Plan](../tasks/00464-subword-tagtest.md) · [Checks](../tasks/00464-subword-tagtest.json)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00476/001_tagtest/verified.json)

**Eight rare IDs found 77 more targets than sixteen on 3,072
new questions.** Every bank improved in both retrieval and
prediction. Whenever the right record made the top eight,
the language model chose it. Of those 1,969 successful
selections, 70 still had at least one wordpiece wrong after
decoding.

**When the real passage was missing, 201 wrong answers got
a high starting weight.** That is 6.54%, above the 5% limit
even at the lower confidence endpoint. Sixteen IDs also
exceeded 5% on the point estimate. The difference between
the two wrong-answer rates remains uncertain.

The mean loss with eight IDs was only 0.00019 extra bits per
subword when the source was missing. This hides 2,654 questions
that got worse, including 160 of the 201 high-weight errors.
The worst high-weight case cost two bits over a 32-subword
continuation. The worst low-weight case cost just 0.09311 bits.

[F471](../00471-subword-tags/README.md) found 1,030 versus 993
targets on 1,536 earlier questions. It also saw high weights on
missing records 5.28% versus 4.58% of the time. The advantage
of eight IDs held on the new stories. The cutoff inherited from
the larger lexical index deserves separate calibration before
relying on the recovered passage.


## Source present

Each row covers the same 3,072 questions. Offered means the true
address appeared among the eight. Exact adds full recovery of the
64 subwords at that address. Gains are bits saved per future
subword over the Recent prediction, with paired 95% intervals.

| Method | Offered | Selected | Exact | Wrong high | Net gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rare8 | 1969 | 1969 | 1899 | 63 | +0.17065 [+0.16264, +0.17860] |
| Rare16 | 1892 | 1892 | 1828 | 59 | +0.16285 [+0.15467, +0.17061] |
| All | 1933 | 1933 | 1865 | 54 | +0.16744 [+0.15944, +0.17522] |

The registered Rare8 minus Rare16 coverage difference was +2.51 [+1.14, +3.94]
percentage points. Net saving increased by +0.00781 [+0.00253, +0.01303]
bits per future subword. Both lower limits cleared zero.

| Bank | Rare8 offered | Rare16 offered | Difference in points | Rare8 gain | Rare16 gain | Difference in bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 471 | 463 | +1.04 | 0.16273 | 0.16197 | 0.00076 |
| 1 | 483 | 465 | +2.34 | 0.16774 | 0.15523 | 0.01250 |
| 2 | 509 | 475 | +4.43 | 0.17955 | 0.16834 | 0.01120 |
| 3 | 506 | 489 | +2.21 | 0.17259 | 0.16583 | 0.00675 |

## Source absent

The other bank cannot supply the right record. Every high
weight goes to a wrong record. A wrong guess can still save bits.

| Method | Wrong high | Percent with 95% interval | Net gain |
| --- | ---: | ---: | ---: |
| Rare8 | 201 | +6.54 [+5.70, +7.42] | −0.00019 [−0.00117, +0.00083] |
| Rare16 | 176 | +5.73 [+4.92, +6.58] | −0.00017 [−0.00115, +0.00084] |
| All | 148 | +4.82 [+4.07, +5.57] | +0.00061 [−0.00031, +0.00160] |

Rare8 exceeded the 5% ceiling. Its difference from Rare16 was
+0.81 [−0.23, +1.82] percentage points. The upper endpoint exceeded
the allowed increase of one point. Mean savings stayed above the
−0.005 floor including the lower endpoint.

Hurt counts questions costing more than Recent. Gross ignores
any savings. It is the total excess on harmed questions divided
by all future subwords in the row. Worst uses bits per 32-subword
question. High and Low condition on the initial weight.

| Method | Group | Questions | Hurt | Hurt share | Net gain | Gross | Worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rare8 | All | 3072 | 2654 | 86.39% | −0.00019 | 0.00492 | 2.00000 |
| Rare8 | High | 201 | 160 | 79.60% | −0.02575 | 0.04173 | 2.00000 |
| Rare8 | Low | 2871 | 2494 | 86.87% | 0.00160 | 0.00234 | 0.09311 |
| Rare16 | All | 3072 | 2675 | 87.08% | −0.00017 | 0.00477 | 2.00000 |
| Rare16 | High | 176 | 148 | 84.09% | −0.02984 | 0.04472 | 2.00000 |
| Rare16 | Low | 2896 | 2527 | 87.26% | 0.00163 | 0.00234 | 0.09311 |
| All | All | 3072 | 2616 | 85.16% | 0.00061 | 0.00409 | 2.00000 |
| All | High | 148 | 116 | 78.38% | −0.01912 | 0.04022 | 2.00000 |
| All | Low | 2924 | 2500 | 85.50% | 0.00161 | 0.00226 | 0.09311 |

## Setup checks

Full uses 1,024 passages, eligible and retrieval use 768, and
each writing date uses 128 eligible passages per bank. All and
Shifted are top-eight hits using the full set of subword IDs.
The last columns are direct-address gains in bits per subword.

| Bank | Full | Eligible | Exact G0–G5 | All | Shifted | Over Recent | Over Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 994 | 742 | 122, 120, 127, 126, 124, 123 | 473 | 6 | 0.30156 | 0.72981 |
| 1 | 990 | 743 | 124, 122, 128, 123, 124, 122 | 496 | 7 | 0.30092 | 0.73195 |
| 2 | 995 | 748 | 125, 124, 127, 121, 126, 125 | 483 | 5 | 0.29438 | 0.72483 |
| 3 | 987 | 740 | 119, 124, 127, 125, 122, 123 | 481 | 7 | 0.28192 | 0.71216 |

All four banks cleared 85% exact on full and eligible records
and 80% within every date. All found above 40%, while shifting
the target by one within its bank returned under 5%. Supplying
the true address beat the recent context alone by more than
0.10 and the shifted address by more than 0.20 bits in each bank.
Reordered controls matched, and perturbing later subwords left
earlier prices unchanged. All seven setup groups passed.

## How the new stories were kept separate

Use the pinned F146 manifest and F257 tokenizer. Of 67,871
stories in TinyStories data49, skip the first 10,831, including
the entire last story touched for the previous report. The
suffix had three empty stories and no canonical repetitions
within itself or against that prefix. One canonical match to
the full listed training and validation shards was excluded.
Canonical here means casefolding and normalizing whitespace.
The 57,036 remaining stories are separate by this check.
Related stories and repeated short phrases remain possible.
Neither data01 nor the closed exam was opened.

Encode stripped stories separately and check exact text and
byte round trips. Seventeen stories had fewer than 64 subwords.
There were 3,836 possible distractors of 64 through 127 subwords.
With seed 4761 take one uniform 128-ID window per longer story.
Store the first 64, use the next 32 as the observed query and
score the final 32. Exclude the 12,836 windows with a four-ID
sequence shared by the source and query, leaving 40,347.

Draw 3,072 eligible stories and 1,024 distractors in shuffled
order. For distractors use their first 64 subwords. Reject
duplicate stored passages, duplicate observations and any
16-ID run shared between an observation and any record. One
proposed eligible item failed this joint check. Fill four banks
with 768 eligible passages and 256 distractors each. Permute
addresses within banks with seed 4762. Search bank 1 instead
of 0 when the source is missing and vice versa. Pair banks 2
and 3 the same way.

## How a record competed

Write each record once using [F442](../00442-subword-lifespan/README.md)'s
Bookends path. Assign dates G0 through G5 cyclically in question
order and again in ascending distractor address order. Preserve
each root and let G5 decode it. Every method receives these same
decoded IDs given the same address.

Build each address from the **original** stored subwords at
write time. Take distinct IDs containing an ASCII letter. Sort
by increasing document frequency, then increasing ID. Rare8
keeps the first eight, Rare16 the first sixteen and All keeps
all of them. The shared table counts presence in the first
65,536 disjoint 64-ID blocks of F257 training. It reproduced
F471's table and all original address controls exactly.

Add `ln(65537 / (1 + frequency))` once for each retained ID also
present in the 32 observed subwords. Search 1,024 addresses by
descending score with smaller address first on a tie. Keep eight.
The frozen F258 model prices the observed span given each reading.
Use the cheapest prediction and prefer earlier rank on ties.
A lead strictly above [F430](../00430-subword-trust/README.md)'s
original lexical cutoff of 24.3860075586 bits, using full
archived precision, earns a 75% starting weight. The remaining
cases get 6.25%. [F437 Soft](../00437-subword-backtest/README.md)
gives the remainder to Recent, which predicts from the observed
span alone. Update both weights by the realized subword
probabilities only after each new wordpiece appears.

Use 5,000 paired percentile resamples within each bank, seed
4763. Each draw keeps the same question across both availability
conditions and every method. Require the point and adverse
95% endpoint of every condition. The tests cover different
stories from the same source. The tokenizer, models and one
assignment to writing dates stay fixed. The result does not
show transfer to new domains or training seeds.

## What it costs

Fixed-width uint16 rows with 65,535 padding take 16 bytes
for Rare8, 32 for Rare16 and 128 for All. The shared 40,000-byte
frequency table adds 9.77 bytes per record over the 4,096
records here. The index exposes some of the stored vocabulary.
The associated root still takes **1,024 bytes per record**.
Keeping the literal 64 IDs would take 128 bytes. This confirms
a useful small index without showing that the payload saves
space. The temporary implementation also materialized a
10,000 by 1,024 Boolean incidence array for each active bank
and scanned all addresses.

Each search uses eight 95-position histories, a 127-position
candidate and a 63-position Recent prediction. This totals
950 language model positions against 63 for Recent alone.
All six method and availability combinations used 17,510,400
positions logically. Offline the exact cache priced 101,287
distinct observed histories of 147,456 requested and 11,943
future histories of 18,432 requested, plus Recent and setup.
The shared RTX 4090 reserved up to 318,767,104 bytes. Preparing
the panel took 75.8 seconds, checks another 11.6 and scoring
20.1. These are measurements of the experiment only.

## Reproduce

Use source `2ddfdd0c`, the F146 cache and pinned raw TinyStories
files, plus frozen F257, F258, F354, F396, F411, F430, F442,
F457 and F471 archives. See [driver](../dev/subword_tagtest.py),
[story selection](../dev/tagtest_data.py), [addressing](../dev/tag_index.py),
[measurement](../dev/tagtest_score.py) and [CPU audit](../dev/audit476.py).
The [local archive](/home/user/data/research/llm-fundamentals/exp_00476/001_tagtest)
contains the selected panel, tags, assignments, packets,
readings, lists, prices, intervals and decisions. From this
directory on GPU 1 in PCI order run

```sh
export CACHE="$(mktemp -d)"
../dev/venv/bin/python ../dev/story_corpus.py "$CACHE"
export OUT="$(mktemp -d)"
make test preflight
# Check setup evidence and lab admission before running
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Five CPU tests and both full development suites passed. A fresh
process regenerated the inputs and scores exactly. The separate
CPU audit checked exclusions, rankings, prices, causal update
costs, missing risks, intervals and the two decisions.
