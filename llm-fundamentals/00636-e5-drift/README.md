# F636 · The records survived. The updated reader forgot how to read them.

[Explore the learning curve](/home/user/data/research/llm-fundamentals/exp_00636/001_drift/index.html) · [Records and checkpoints](/home/user/data/research/llm-fundamentals/exp_00636/001_drift/) · [Plan](../tasks/00624-e5-drift.md) · [Campaign](../../MEMORY_SIX_HOURS.md)

**New learning passed and retention failed.** The projection learned
992 of 1,024 new questions while old answers fell from 1,014 to 14.
After just 16 updates only 59 of the original 118 complete sets still
worked. By 64 updates none did. Restoring the original projection
reproduced every old token choice and both leading logits in both
storage formats. The records, E5 writer and Qwen stayed fixed throughout.

| Updates | Old answers / 1,024 | Old sets / 128 | Same old sets / 118 | New answers / 1,024 | New sets / 128 |
|---:|---:|---:|---:|---:|---:|
| 0 | 1,014 | 118 | 118 | 0 | 0 |
| 16 | 894 | 61 | 59 | 612 | 0 |
| 64 | 504 | 0 | 0 | 900 | 59 |
| 256 | 134 | 0 | 0 | 957 | 87 |
| 1,024 | 39 | 0 | 0 | 959 | 89 |
| 4,096 | 14 | 0 | 0 | 992 | 101 |

Each complete set, or panel, tests two actor orders, both directions
of transfer and both times. The reader must name the owner before and
after the event. Even 894 individual successes concealed the loss
of half the earlier complete panels. These are sampled checkpoints,
so we cannot place the first failure at one exact update.

## Where did the old answers go?

The reader substituted the **new names** on 794 of 1,024 old questions
by the end. The diagnostic nearest words in the reconstructed slots
identified all 384 original colors but just three first names and four
last names. Verb recognition also fell to seven of 384. This localizes
a failure in how the learned projection supplies old content to Qwen.
It does not establish which internal weights caused it.

The new training data replaces all 16 people and changes “gave” and
“received” to “handed” and “took”. A person who took the box from
someone owns it afterwards. The two untrained combinations separate
these changes. New names with old verbs rose from zero to 499 answers
but solved zero complete panels. Old names with new verbs fell from
521 to zero answers, also without a complete panel. All four versions
worked with the original sentences. Even the first adapter interpreted
only one of the two new verb directions reliably. This is limited
transfer to familiar templates in new combinations.

## Protocol

Use the [F627 projection](../00627-e5-reader/README.md), its unchanged
input normalization and the [F635 archive](../00635-e5-rolecodes/README.md).
A single supplied event address selects one stored 768-dimensional E5
vector. A 768 → 256 → 10,240 network transcribes it to five variable
Qwen embeddings. Three constant positions restore the event template.
One frozen Qwen2.5-3B-Instruct answers with an unrestricted next token.
Ties fail. Neither the event query nor the correct owner enters the fit.

[Generate the new material](../dev/e5_memory/drift_cases.py) by mapping
names after splitting. There are 84 training, nine pilot and 24 test
name pairs without overlap. Each version uses the same coordinates.
Each new name occurs in both training positions. The changed versions
are described as Names, Verbs and New (both). Old keeps original names
and verbs. Their repeated prompts do not increase the number of
independent clusters.

**Qualification.** All 15 [checks](../dev/e5_memory/drift_gate.py)
passed. Each changed text pilot got 128/128 questions, 16/16 panels and
zero correct on empty and opposite inputs. Before learning, New raw
got zero. The F635 raw and byte reader outputs matched exactly. We
checked distinct vectors on the actual inputs, the eight Qwen positions
and exact text versus embedding prompt boundaries. All main text gates
passed. On each row we also looked up the same reader's prediction for
a fixed actor order and for an unrelated pair using verified addresses
and the identical question. Neither solved any panels.

**Adaptation.** [Train only the projection](../dev/e5_memory/drift_fit.py),
2,828,544 parameters, on the 2,688 incoming raw events and their literal
embedding targets. Use seed 636 and fresh AdamW for 4,096 updates of
128 samples with replacement. Clip norm at one. Cosine decay from
0.001 to 0.0001, weight decay 0.01. No old examples or answers in
training. The final normalized training MSE was 0.000305. One RTX 3090
took 8.48 s for the training segments, 9.03 s through the final save.
Peak allocated CUDA memory was 570,472,448 bytes for training and
6,655,715,328 for the main reader evaluation.

## How we decided

The New raw answers passed 70%. They retained 101 of 120 correct text
panels, exceeding the required half, and gained 101 against the frozen
projection, exceeding the required 16. Against frozen, fixed order and
unrelated the paired panel gain was 78.91 percentage points (95% interval
62.69 to 92.54) in each case. Against text the gap was −14.84 points
(−29.01 to −3.94). Intervals use 20,000 paired draws of the same 24
original unordered name-pair clusters, seed 636.

At 4,096 updates Old raw kept zero of 118, well under the required
107. Byte kept zero of its own 116 successes and zero of the original
118. It answered 11 Old questions. On New, Byte reached the same 992
answers and 101 panels as raw. This failure persists even with full
precision records. **Saving the old reader is a working recovery
control.** It adds 11,320,320 tensor bytes including buffers
(11,322,901 bytes on disk) and requires a way to choose the version.
We supplied that choice explicitly. There is no automatic routing
result here.

<details>
<summary>All checkpoints, distinct panels and paired changes</summary>

Kept, lost, gained and percentage-point changes use each cell's Raw0
as reference. Each cell has 768 distinct prompts and 96 distinct panels.

| Cell | Storage and step | Answers | Panels | Kept | Lost | Gained | Change, pp [95% CI] | Distinct rows | Distinct panels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| old | Raw0 | 1014 | 118 | 118 | 0 | 0 | +0.00 [+0.00, +0.00] | 761 | 89 |
| old | Byte0 | 1012 | 116 | 114 | 4 | 2 | -1.56 [-9.45, +4.35] | 761 | 89 |
| old | Raw16 | 894 | 61 | 59 | 59 | 2 | -44.53 [-59.32, -29.08] | 668 | 44 |
| old | Raw64 | 504 | 0 | 0 | 118 | 0 | -92.19 [-100.00, -79.07] | 373 | 0 |
| old | Raw256 | 134 | 0 | 0 | 118 | 0 | -92.19 [-100.00, -79.07] | 93 | 0 |
| old | Raw1024 | 39 | 0 | 0 | 118 | 0 | -92.19 [-100.00, -79.07] | 29 | 0 |
| old | Raw4096 | 14 | 0 | 0 | 118 | 0 | -92.19 [-100.00, -79.07] | 10 | 0 |
| old | Byte4096 | 11 | 0 | 0 | 118 | 0 | -92.19 [-100.00, -79.07] | 8 | 0 |
| new | Raw0 | 0 | 0 | 0 | 0 | 0 | +0.00 [+0.00, +0.00] | 0 | 0 |
| new | Byte0 | 0 | 0 | 0 | 0 | 0 | +0.00 [+0.00, +0.00] | 0 | 0 |
| new | Raw16 | 612 | 0 | 0 | 0 | 0 | +0.00 [+0.00, +0.00] | 452 | 0 |
| new | Raw64 | 900 | 59 | 0 | 0 | 59 | +46.09 [+27.64, +65.25] | 677 | 46 |
| new | Raw256 | 957 | 87 | 0 | 0 | 87 | +67.97 [+49.62, +84.80] | 724 | 68 |
| new | Raw1024 | 959 | 89 | 0 | 0 | 89 | +69.53 [+51.26, +85.94] | 728 | 72 |
| new | Raw4096 | 992 | 101 | 0 | 0 | 101 | +78.91 [+62.69, +92.54] | 747 | 79 |
| new | Byte4096 | 992 | 101 | 0 | 0 | 101 | +78.91 [+62.69, +92.54] | 747 | 79 |
| names | Raw0 | 0 | 0 | 0 | 0 | 0 | +0.00 [+0.00, +0.00] | 0 | 0 |
| names | Raw4096 | 499 | 0 | 0 | 0 | 0 | +0.00 [+0.00, +0.00] | 373 | 0 |
| verbs | Raw0 | 521 | 0 | 0 | 0 | 0 | +0.00 [+0.00, +0.00] | 393 | 0 |
| verbs | Raw4096 | 0 | 0 | 0 | 0 | 0 | +0.00 [+0.00, +0.00] | 0 | 0 |

</details>

<details>
<summary>Role, verb, both directions and name intrusions</summary>

Each of the first six counts is out of 512. The name, other and tie
columns partition all 1,024 responses. Forward means gave or handed.
Inverse means received or took.

| Cell | Path | Before | After | Forward | Inverse | Both times | Both orders | Old names | New names | Other | Ties |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| old | Raw0 | 512 | 502 | 512 | 502 | 502 | 502 | 1024 | 0 | 0 | 0 |
| old | Byte0 | 512 | 500 | 512 | 500 | 500 | 500 | 1024 | 0 | 0 | 0 |
| old | Raw16 | 468 | 426 | 443 | 451 | 403 | 412 | 999 | 15 | 7 | 3 |
| old | Raw64 | 255 | 249 | 181 | 323 | 145 | 157 | 632 | 339 | 41 | 12 |
| old | Raw256 | 62 | 72 | 37 | 97 | 9 | 14 | 212 | 644 | 156 | 12 |
| old | Raw1024 | 11 | 28 | 4 | 35 | 0 | 0 | 120 | 719 | 162 | 23 |
| old | Raw4096 | 4 | 10 | 0 | 14 | 0 | 0 | 83 | 794 | 137 | 10 |
| old | Byte4096 | 3 | 8 | 0 | 11 | 0 | 0 | 79 | 788 | 142 | 15 |
| new | Raw0 | 0 | 0 | 0 | 0 | 0 | 0 | 865 | 1 | 146 | 12 |
| new | Byte0 | 0 | 0 | 0 | 0 | 0 | 0 | 871 | 1 | 144 | 8 |
| new | Raw16 | 281 | 331 | 304 | 308 | 130 | 150 | 0 | 1008 | 0 | 16 |
| new | Raw64 | 431 | 469 | 445 | 455 | 390 | 395 | 2 | 1018 | 0 | 4 |
| new | Raw256 | 476 | 481 | 483 | 474 | 445 | 456 | 0 | 1023 | 0 | 1 |
| new | Raw1024 | 488 | 471 | 492 | 467 | 449 | 459 | 0 | 1015 | 4 | 5 |
| new | Raw4096 | 502 | 490 | 502 | 490 | 480 | 480 | 3 | 1017 | 1 | 3 |
| new | Byte4096 | 502 | 490 | 502 | 490 | 480 | 480 | 3 | 1017 | 1 | 3 |
| names | Raw0 | 0 | 0 | 0 | 0 | 0 | 0 | 960 | 0 | 60 | 4 |
| names | Raw4096 | 220 | 279 | 456 | 43 | 211 | 211 | 4 | 986 | 22 | 12 |
| verbs | Raw0 | 253 | 268 | 500 | 21 | 245 | 244 | 1018 | 0 | 5 | 1 |
| verbs | Raw4096 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 987 | 13 | 19 |

</details>

<details>
<summary>Slot diagnostics, damaged controls and original text</summary>

For diagnostics, look up the nearest embedding within the union of
both training vocabularies by slot on 384 unique events. Exact requires
all five. These nearest words never enter the predictions. Fixed and
Unrelated report complete panels out of 128.

| Cell | Path | Name 1 | Verb | Color | Prep | Name 2 | Exact | Fixed | Unrelated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| old | Raw0 | 384 | 384 | 384 | 384 | 384 | 384 | 0 | 0 |
| old | Byte0 | 384 | 384 | 384 | 384 | 384 | 384 | 0 | 0 |
| old | Raw16 | 366 | 296 | 384 | 346 | 379 | 279 | 0 | 0 |
| old | Raw64 | 232 | 210 | 384 | 342 | 274 | 143 | 0 | 0 |
| old | Raw256 | 24 | 187 | 384 | 340 | 74 | 4 | 0 | 0 |
| old | Raw1024 | 5 | 105 | 380 | 319 | 10 | 1 | 0 | 0 |
| old | Raw4096 | 3 | 7 | 384 | 289 | 4 | 0 | 0 | 0 |
| old | Byte4096 | 2 | 5 | 384 | 286 | 4 | 0 | 0 | 0 |
| new | Raw0 | 0 | 0 | 364 | 193 | 0 | 0 | 0 | 0 |
| new | Byte0 | 0 | 0 | 364 | 194 | 0 | 0 | 0 | 0 |
| new | Raw16 | 177 | 384 | 384 | 384 | 293 | 117 | 0 | 0 |
| new | Raw64 | 337 | 384 | 384 | 384 | 373 | 335 | 0 | 0 |
| new | Raw256 | 368 | 384 | 384 | 384 | 384 | 368 | 0 | 0 |
| new | Raw1024 | 368 | 384 | 384 | 384 | 383 | 368 | 0 | 0 |
| new | Raw4096 | 376 | 384 | 384 | 384 | 384 | 376 | 0 | 0 |
| new | Byte4096 | 376 | 384 | 384 | 384 | 384 | 376 | 0 | 0 |
| names | Raw0 | 0 | 383 | 383 | 383 | 0 | 0 | 0 | 0 |
| names | Raw4096 | 269 | 0 | 384 | 197 | 361 | 0 | 0 | 0 |
| verbs | Raw0 | 343 | 0 | 384 | 192 | 339 | 0 | 0 | 0 |
| verbs | Raw4096 | 0 | 276 | 384 | 272 | 1 | 0 | 0 | 0 |

| Cell | Control | Rows | Panels | Before | After | Forward | Inverse | Actor pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| old | Text | 1015 | 119 | 512 | 503 | 512 | 503 | 503 |
| old | Empty | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| old | ReverseText | 7 | 0 | 0 | 7 | 0 | 7 | 0 |
| new | Text | 1016 | 120 | 512 | 504 | 512 | 504 | 504 |
| new | Empty | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| new | ReverseText | 8 | 0 | 0 | 8 | 0 | 8 | 0 |
| names | Text | 1015 | 119 | 512 | 503 | 512 | 503 | 503 |
| names | Empty | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| names | ReverseText | 8 | 0 | 0 | 8 | 0 | 8 | 0 |
| verbs | Text | 1023 | 127 | 512 | 511 | 512 | 511 | 511 |
| verbs | Empty | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| verbs | ReverseText | 1 | 0 | 0 | 1 | 0 | 1 | 0 |

</details>

## Reproduce

Plan `210332fb`, [reading path](../dev/e5_memory/drift_path.py) and
controls `9879976a`, training `ec690f58`,
[version comparison](../dev/e5_memory/drift_run.py) `d26c2aca` and
[independent audit](../dev/e5_memory/drift_audit.py) `4b9af1f4`.
The [interactive results](page.py) at `471b0064` passed the offline
browser checks from 320 to 1,200 pixels.
Use the previous archives and local frozen models, then run

```sh
make -C llm-fundamentals/00636-e5-drift all OUT="$(mktemp -d)"
```

The CPU audit checked all training samples and snapshot changes,
normalization, tokens, role and reversal decisions, version replay,
paired estimates and decisions. It checked bounds on the diagnostic
slot counts. Development tests passed before and after. The open
evaluation has one starting checkpoint, one schedule, known event
addresses and a small grammar. The closed exam remained sealed.
Next test whether a summary of old hidden activations can protect
old outputs while fitting one shared reader.
