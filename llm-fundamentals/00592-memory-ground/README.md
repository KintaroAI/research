# F592 · A learned translation restored the assignments

**Passed on this controlled task.** [Plan](../tasks/00580-memory-ground.md)
· [Checks](../tasks/00580-memory-ground.json) · [Fit and readout](../dev/memory_ground.py)
· [Geometry](../dev/memory_geometry.py) · [CPU recount](../dev/memory_ground_audit.py)
· [Scores](/home/user/data/research/llm-fundamentals/exp_00592/001_ground/results.json)
· [Replay](/home/user/data/research/llm-fundamentals/exp_00592/001_ground/verify.log)
· Source `a6d0aa3d` · Tag `exp/00592`

**A frozen reader solved 76/128 complete scenes from continuous
vectors with punctuation. Removing punctuation left 8/128. Compact
text solved 87/128.** Nobody trained the adapter to answer a question.
We taught it how to translate each record into four lexical slots.
The test supports a supervised interface to the reader. It leaves
the emergence of a common language open.

## Where the content came from

Use the independent held-out pairs of [F590](../00590-memory-reader/README.md),
the two F314 roots and the shared 4,467,200-parameter network of
[F591](../00591-memory-bridge/README.md). Keep one context. During
training, turn each record into two color–value pairs in its clause
order. Regress the four varying positions to Qwen's frozen input
embeddings. Constant punctuation fills the other four positions.
The targets specify both the lexical content and the roles. They
are supplied by the generator using only that record's assignments.
There is no question or second record in this training loss.

At inference, the MLP receives only the two FP16 vectors of one
record at a time. It outputs four continuous vectors, with no
nearest-word operation in the primary arm. Only after this does
Qwen see both records and a question. The lexical control snaps
each vector to the closest permissible embedding by cosine. It has
access to the role alphabet. All four lexical positions were
recovered on all 248 distinct object records and 244 owner records.
Snapping exactly restored the compact inputs. This route can
effectively recover a shorthand transcription.

## Held-out answers

| Input | Correct / 1,024 | Unrestricted / 1,024 | All four / 256 | All eight / 128 | Opposite order / 62 | Positions |
|---|---:|---:|---:|---:|---:|---:|
| English, F590 | 961 | 962 | 201 | 88 | 26 | 51 |
| Compact or snapped | 945 | 945 | 197 | 87 | 26 | 37 |
| Learned continuous | 926 | 913 | 180 | 76 | 25 | 37 |
| Same vectors without punctuation | 615 | 593 | 32 | 8 | 0 | 31 |
| Hold A constant | 512 | 501 | 0 | 0 | 0 | 37 |
| Hold B constant | 509 | 499 | 0 | 0 | 0 | 37 |

The reader tracked both versions of A in 414/512 pairs and B in
431/512. It solved 51/66 aligned scenes and 25/62 with opposite
clause order. All three point gates passed (70% rows, 44 whole scenes,
13 in opposite order). The paired complete-scene difference against
each erasure was +59.4 points [50.8, 68.0], versus compact
−8.6 [−14.8, −3.1] and versus no punctuation +53.1 [44.5, 61.7].
These are 95% scene bootstrap intervals with shared words and
one fitted model. The plain control retains newlines. Removing
punctuation also changes positions and boundaries. F591 used a
different loss, fewer updates and fewer reader positions.

## Does vector similarity itself recognize the relationship?

For each independent event compare a paraphrase against a foil
that exchanges the assignments using identical words. A separate
probe reverses clause order in both options. All strings decoded
exactly through the historical writer. Score cosine on flattened
vectors. Count a pair only if it wins under both assignments.

| Source | Same-order paraphrase, individual | Paired | Reordered, individual |
|---|---:|---:|---:|
| Original object roots | 128/248 | 4/124 | 0/248 |
| Mapped object slots | 129/248 | 12/124 | 0/248 |
| Original owner roots | 97/244 | 0/122 | 0/244 |
| Mapped owner slots | 52/244 | 0/122 | 0/244 |

The word-count control tied everywhere. **All 492 reordered matches
failed for both vector types.** Flattening compares slots at fixed
positions. A correctly readable message can be a poor search key.
Compare the two possible alignments before using cosine for recall.

## Checks and reproduction

Eight recovered every original token in the 62 unique pilot events
of each type. The 256 pilot embedding sequences made from teacher
slots and punctuation matched the actual compact text exactly
(245 answers and 27 complete scenes). The full compact control
reproduced every F590 logit pair. Frozen parameters, update,
permutation and damaged metrics passed. The saved adapter reproduced
every reported answer and geometry comparison. A separate CPU
audit checked outcomes and slot counts. Only the open fixture was used.

Use the [F590 environment](../00590-memory-reader/README.md#reproduction),
verified F590 result files, F257 tokenizer and F314 Eight. One RTX
4090, seed 591, 4,096 updates of 128 events, AdamW .0003, clip 1.
Fitting took 8.17 s after loading and caching. Scoring 1,024
continuous prompts took 2.35 s with cached vectors. A root occupies
1,024 bytes per record, far more than the short text. The 37-position
interface equals compact text in length. The result does not
establish a storage or speed advantage.

```sh
export OUT=$(mktemp -d)
make test pilot
make run verify audit
```
