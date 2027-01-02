# F635 · Which compressed memories still tell us who had the box?

[Answers and codes](/home/user/data/research/llm-fundamentals/exp_00635/001_rolecodes/) · [Plan](../tasks/00623-e5-rolecodes.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Keep the eight-bit version for reading events.** It preserved 114 of
the same 118 complete ownership panels at 772 bytes per record without
a dictionary. The four-bit alternative passed the passage search test
but kept just 41 panels. It still distinguished all 384 events by code.
When we inspected the predicted words, errors were concentrated in the
two name positions. The four-bit version reproduced every verb, color
and preposition in the nearest-token diagnostic.

## A test of who did what

Write one E5 vector per transfer before asking a question. Freeze the
[F634](../00634-e5-codes/README.md) dictionaries fitted to article windows
and the [F627](../00627-e5-reader/README.md) transcription projection
and Qwen2.5-3B-Instruct. An example panel asks about Alice giving a box
to Bob, Bob giving it to Alice, Alice receiving it from Bob and Bob
receiving it from Alice. Ask for the owner **before** and **after** each
event. All eight unrestricted next-token answers must be correct. A tie
fails. Each question gets one supplied address. There is no search.

We compared each payload with Raw using the same 1,024 questions and
128 panels. Kept is the number of Raw's 118 successes still correct.
The point criterion was 107. Byte and IDByte passed. Byte's uncertainty
interval extends below 90%. The final column shows an independent type
of measurement on different material, the 8,154 successful passage
lookups in F634. It cannot predict this reader's accuracy.

| Method | Answers | Panels | Kept | Lost | New | Kept % [95% CI] | F634 kept % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 1014 | 118 | 118 | 0 | 0 | 100.00 [100.00, 100.00] | 100.00 |
| ID | 70 | 0 | 0 | 118 | 0 | 0.00 [0.00, 0.00] | 37.90 |
| Byte | 1012 | 116 | 114 | 4 | 2 | 96.61 [88.89, 100.00] | 99.96 |
| Nibble | 879 | 41 | 41 | 77 | 0 | 34.75 [22.95, 48.11] | 99.45 |
| IDByte | 1015 | 119 | 117 | 1 | 2 | 99.15 [97.30, 100.00] | 100.00 |
| IDNibble | 969 | 87 | 85 | 33 | 2 | 72.03 [60.83, 82.46] | 99.85 |
| PQ | 88 | 0 | 0 | 118 | 0 | 0.00 [0.00, 0.00] | 93.16 |
| IDPQ | 80 | 0 | 0 | 118 | 0 | 0.00 [0.00, 0.00] | 79.02 |
| Broken | 233 | 0 | 0 | 118 | 0 | 0.00 [0.00, 0.00] | 31.82 |

One residual byte per coordinate and an ID improved observed retention
from 114 to 117 at a cost of another 12 MiB for the dictionary. The
reported interval for IDByte's net change against Raw includes zero.
The two methods each kept 88 of the same 89 **distinct** successes.
Broken shifts the residual to another address at the same cost as IDByte.
It solved no panels. ID, PQ and IDPQ also solved none. Especially
important for PQ, the 93.16% passage retention did not transfer here.

## Controls and subgroups

All 13 [admission checks](../dev/e5_memory/rolecodes_gate.py) passed.
Verbatim text got 1,015 answers and 119 panels. The original continuous
reader got 1,014 and 118. Removing the record or using an unrelated
one gave zero answers. Reversing the continuous record gave 10 answers.
Holding order fixed gave 512. No damaged reference solved a panel.
The prior top two logits and decisions matched exactly across all
original conditions. There were 84 training, nine pilot and 24 test
name pairs, disjoint across splits.

Each verb, time and pair column has 512 trials. Actors requires both
directions with a fixed question. Times requires both times on an event.
There are 768 distinct prompts and 96 distinct panels. We used 20,000
paired bootstrap draws with seed 635 over 24 unordered name pairs,
keeping repeats together.

| Method | Gave | Received | Before | After | Actors | Times | Unique answers | Unique panels | Unique kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 512 | 502 | 512 | 502 | 502 | 502 | 761 | 89 | 89 |
| ID | 33 | 37 | 24 | 46 | 0 | 0 | 49 | 0 | 0 |
| Byte | 512 | 500 | 512 | 500 | 500 | 500 | 761 | 89 | 88 |
| Nibble | 461 | 418 | 458 | 421 | 381 | 382 | 661 | 32 | 32 |
| IDByte | 512 | 503 | 512 | 503 | 503 | 503 | 761 | 89 | 88 |
| IDNibble | 501 | 468 | 492 | 477 | 460 | 462 | 730 | 67 | 66 |
| PQ | 43 | 45 | 25 | 63 | 0 | 0 | 59 | 0 | 0 |
| IDPQ | 36 | 44 | 21 | 59 | 0 | 0 | 55 | 0 | 0 |
| Broken | 189 | 44 | 118 | 115 | 14 | 82 | 174 | 0 | 0 |

## Lost information or a reader that cannot use it?

Of 192 distinct pairs differing in actor order, 147 collapsed to an
identical single ID. The 384 transfer records used just nine of 4,096
available IDs. At most six panels could possibly pass given these
same-verb collisions. Other failures require more care. IDPQ preserved
all 384 distinctions and still got zero panels. Being distinct gives
the reader a chance but does not establish that it learned to use it.

The final six columns below check all 384 unique records. Take nearest
training-vocabulary embeddings by slot after projection. Exact requires
all five varying positions. The three constant positions come from the
template. These nearest words never correct the actual continuous
inputs to Qwen. Even perfect nearest decoding does not imply identical
continuous reader decisions.

| Method | Codes | Collisions | Panel ceiling | Unique ceiling | First | Verb | Color | Prep | Last | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 384 | 0 | 128 | 96 | 384 | 384 | 384 | 384 | 384 | 384 |
| ID | 9 | 147 | 6 | 5 | 33 | 199 | 69 | 199 | 22 | 0 |
| Byte | 384 | 0 | 128 | 96 | 384 | 384 | 384 | 384 | 384 | 384 |
| Nibble | 384 | 0 | 128 | 96 | 332 | 384 | 384 | 384 | 361 | 323 |
| IDByte | 384 | 0 | 128 | 96 | 384 | 384 | 384 | 384 | 384 | 384 |
| IDNibble | 384 | 0 | 128 | 96 | 369 | 384 | 384 | 384 | 379 | 368 |
| PQ | 381 | 3 | 123 | 93 | 61 | 203 | 94 | 205 | 18 | 0 |
| IDPQ | 384 | 0 | 128 | 96 | 36 | 228 | 124 | 227 | 34 | 0 |
| Broken | 384 | 0 | 128 | 96 | 171 | 11 | 286 | 11 | 179 | 2 |

## Cost and scope

| Method | B per event | Total payload B | Dictionary B | Panel change, pp [95% CI] | Reader s |
|---|---:|---:|---:|---:|---:|
| Raw | 3072 | 1,179,648 | 0 | 0.00 [0.00, 0.00] | 4.36 |
| ID | 2 | 768 | 12,582,912 | -92.19 [-100.00, -79.36] | 4.15 |
| Byte | 772 | 296,448 | 0 | -1.56 [-9.52, 4.35] | 4.19 |
| Nibble | 388 | 148,992 | 0 | -60.16 [-73.28, -45.80] | 4.93 |
| IDByte | 774 | 297,216 | 12,582,912 | 0.78 [-2.27, 4.55] | 4.46 |
| IDNibble | 390 | 149,760 | 12,582,912 | -24.22 [-36.13, -12.60] | 4.4 |
| PQ | 32 | 12,288 | 786,432 | -92.19 [-100.00, -79.36] | 4.17 |
| IDPQ | 34 | 13,056 | 13,369,344 | -92.19 [-100.00, -79.36] | 4.16 |
| Broken | 774 | 297,216 | 12,582,912 | -92.19 [-100.00, -79.36] | 4.18 |

Panel change is net accuracy change against Raw in percentage points.
The reader times are single runs, with peak allocated CUDA memory of
6,648,652,288 bytes on one RTX 3090. Exclude encoder, original text,
navigation, addresses, decoding buffers and language model from the
listed archive bytes. The fixed projection and its buffers add
11,320,320 bytes. For this short grammar the eight original token IDs
alone would take just **32 bytes per record** with int32. Store those
originals if the only goal is to preserve this text cheaply. The tests
address whether a vector already stored for retrieval can also serve
as a reliable input to a reader. Direct four-bit keys remain useful
to shortlist originals. The experiments do not isolate the effects
of vocabulary shift, quantization noise and lack of reader adaptation.

## Reproduce

Plan `3df84d7b`, [scoring](../dev/e5_memory/rolecodes_score.py)
and archive checks `b0321154`, [reader](../dev/e5_memory/rolecodes_run.py)
and [audit](../dev/e5_memory/rolecodes_audit.py) `0f3f5b93`.
With the F627 and F634 archives and pinned local Qwen from F627, run

```sh
make -C llm-fundamentals/00635-e5-rolecodes all OUT="$(mktemp -d)"
```

The development suite passed before and after. A second GPU pass
reproduced all 9,216 decisions, both best scores, diagnostics and panels.
A separate CPU audit recomputed assignments and decoded hashes, matched
the tokenizer to each prediction, and verified the controls, collision
ceilings, panel counts and intervals. It bounds the lexical diagnostic
and leaves its exact replication to the GPU pass. One trained interface,
open data only. No closed exam or learning during this comparison.
