# F593 · Changing a verb broke the bridge

**Negative on question and wording transfer.**
[Plan](../tasks/00581-memory-transfer.md) · [Checks](../tasks/00581-memory-transfer.json)
· [Reader](../dev/memory_transfer.py) · [Alignment](../dev/memory_alignment.py)
· [Independent scores](../dev/memory_transfer_audit.py)
· [Results](/home/user/data/research/llm-fundamentals/exp_00593/001_transfer/results.json)
· [Replay](/home/user/data/research/llm-fundamentals/exp_00593/001_transfer/verify.log)
· Trial source `367756d4` · Audit `75a10597` · Tag `exp/00593`

**The same vectors solved 26/128 scenes in reverse versus 94 with English.
Changing both verbs left 0/128 forward scenes versus 84 with English.**
The answer model received useful information for the original task.
Two different limits appear when reusing it.

## Ask the other question

Freeze [F592](../00592-memory-ground/README.md) and both pretrained models.
Use the exact same two records and eight interventions. For the reverse
question ask what a given person holds and prefill “The object is the”.
This makes every candidate object one leading-space token. Both
directions have the same binary answer-index function. Count the
first token without restricting answers separately.

| Direction and input | Row / 1,024 | All eight / 128 | Opposite / 62 | Unrestricted |
|---|---:|---:|---:|---:|
| Forward English | 961 | 88 | 26 | 962 |
| Forward vectors | 926 | 76 | 25 | 913 |
| Reverse English | 963 | 94 | 37 | 792 |
| Reverse canonical compact text | 763 | 24 | 2 | 692 |
| Reverse vectors | 763 | 26 | 2 | 693 |

Reverse vectors exceeded the 70% row threshold and beat both
fixed-record controls by 20.3 points on whole scenes, paired 95%
interval [13.3, 27.3]. They missed 44 complete and 13 opposite-order
scenes. Relative to English the complete-scene difference was −53.1
points [−61.7, −43.8]. Even the correct compact rendering was hard
to read in reverse. This result depends on the prompt and the format.

## Rephrase the memory while preserving the question

Replace “is in” by “lies in” in the object record and “is with”
by “belongs to” in the ownership record. These changes preserve
token counts. Direct reuses the other sentence forms in F590.

| Rewritten record | English rows | Learned rows | English scenes | Learned scenes |
|---|---:|---:|---:|---:|
| First verb | 926 | 522 | 78 | 0 |
| Second verb | 995 | 528 | 106 | 1 |
| Both verbs | 927 | 515 | 84 | 0 |
| First direct | 956 | 500 | 88 | 0 |
| Second direct | 813 | 512 | 43 | 0 |
| Both direct | 824 | 495 | 65 | 0 |

The direct rows with weak English are diagnostics. For both new
verbs the complete-scene gap to English was −65.6 points
[−73.4, −57.0]. F314 decoded every distinct original, changed and
direct record exactly. Of 1,024 appearances per role, all four
nearest lexical positions were correct in only 56 object and four
owner records with changed verbs. The adapter lost the relation
even when a single record changed. A robust decoder does not
guarantee a robust adapter.

## Does order-independent comparison repair retrieval?

Reopen neither message. For each candidate try matched and exchanged
alignments between two blocks, using the higher average cosine.
The comparison with a matched word set is forced to change sides
when we swap both assignments. Each cell gives paired wins for
objects out of 124 and owners out of 122. The product key sums the
elementwise products of the two learned vectors in each clause.

| Probe | Root fixed | Root best | Mapped fixed | Mapped best | Mapped mean | Product |
|---|---:|---:|---:|---:|---:|---:|
| Order only | 0, 0 | 2, 0 | 0, 0 | 124, 122 | 5, 0 | 124, 122 |
| Verbs | 124, 122 | 124, 122 | 124, 122 | 120, 100 | 4, 11 | 112, 101 |
| Verbs and order | 0, 0 | 1, 0 | 0, 0 | 91, 59 | 1, 4 | 93, 77 |
| Direct wording | 4, 0 | 7, 0 | 12, 0 | 12, 10 | 4, 2 | 24, 27 |

Both the best mapped alignment and product fixed every pure
reordering. Neither reached 80% on all probes. The unmodified
roots solved all verb-only pairs through relative similarity even
though the reader's learned translation failed. These are two-way
probes, with no archive search cost or recall estimate.

## Checks and reproduction

Only open synthetic cases. Each pilot form restored 62/62 records
per role. The explicit reverse instruction won the prompt pilot
on minimum whole groups (8 vs 7 across English and compact). Both
erased assignments gave zero. All 256 forward pilot embeddings
matched the previous path. The original 1,024 soft answers matched
F592. Run and replay on the same 4090. A CPU recount checks the
reverse facts, scores, alignment maxima, candidate pairs and writer
counts. The same evidence is reused across conditions.

```sh
export OUT=$(mktemp -d)
make test pilot
make run verify audit
```

Use [F590 dependencies](../00590-memory-reader/README.md#reproduction)
with F592 weights, F314 Eight, F257 tokenizer and the verified F592
rows. No gradients or new training.
