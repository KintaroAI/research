# F260 · Do nearby summaries unpack the same event?

**Complete · Negative** · [Plan](../tasks/00248-subword-events.md)
· [Panel and scores](../dev/subword_events.py) · [Frozen evaluation](../dev/subword_events_run.py)
· [Tests](../dev/test_subword_events.py) · [Independent recount](../dev/audit260.py)
· Source `c9851296` · `exp/00260`
· [Scores and examples](/home/user/data/research/llm-fundamentals/exp_00260/001_events/verified.json)

**Perfect reconstruction still produced the wrong neighbor every time
the order of names changed.** The two continuous channels matched an
elementary rule that compares tokens by position. The discrete channel
gave one constant answer.

## A fixed example

Here is Vector on group 350, comparison 10. Both alternatives have the
same words. The reported similarity is cosine after centering each
slot on unrelated validation text. All three lines were decoded exactly.

| Relation to the query | Unpacked text | Similarity |
|---|---|---:|
| Query | Then Ben handed the pen to Sue. | 1.0000 |
| Same event | Then Sue got the pen from Ben. | 0.5815 |
| Reversed event | Then Ben got the pen from Sue. | **0.7030** |

The mistake happens when selecting a message. Once supplied with
the right message, the decoder has no trouble recovering the scene
in words. In group 175 comparison 7, Tim got a pen from Max. When the
paraphrase also began with Tim, Vector picked the correct event
with similarity 0.8473 versus 0.7106.

## All results

Freeze the terminal [F259](../00259-subword-slots/README.md)
Mean, Vector and Hard models. Build 66 unordered pairs of 12 names
crossed with eight objects and four forms of giving and receiving,
each in both directions. All sentences have eight [F257](../00257-subword-corpus/README.md)
subwords. One literal training overlap removed the entire Max, Lily,
ball group. No validation or report hit. The 527 remaining groups
give 4,216 clauses and 8,432 comparisons. Adjacent candidates differ
only in the names. Queries use a different verb from the candidates.

| Model | Unique messages | Exact events | Same order | Opposite order | All |
|---|---:|---:|---:|---:|---:|
| Mean | 4,216 | 100% | 100% | 0% | 50% |
| Vector | 4,216 | 100% | 100% | 0% | 50% |
| Hard | 1 | 0% | 50% | 50% | 50% |
| Token matches by position | — | — | 100% | 0% | 50% |
| Unordered tokens | — | — | 50% | 50% | 50% |

Each order accounts for 4,216 comparisons. Ties score half. Hard
tied every time, decoded eight periods, and earned zero strict wins.
The continuous arms had no ties and recovered every token. The
stricter test requiring both a correct choice and a correctly decoded
event thus scored 100% then 0% for each continuous arm. Relative
to the far candidate, the near candidate improved event recovery by
100 percentage points for preserved order and hurt by 100 points for
changed order. Hard's advantage was zero. Raw cosine and the contrast
between directions in each template gave the same order dependence.

We required at least 60% balanced accuracy with the lower 95% bound
above 50%, plus a positive lower bound on the decoded advantage in
**each** order. No model passed. Each stratum was constant across
all name pairs. The 5,000 paired bootstrap draws and leaving out
individual actors therefore gave the point estimates themselves.
This certainty concerns the measured templates only. Names recur
across pairs. We cannot infer performance on natural paraphrases,
unfamiliar verbs, longer passages or a learned retrieval function.
Nothing here rules out learning a different distance on these vectors.

## Verification and reproduction

The ideal direction-aware control passed both orders. The order
and word-bag controls reproduced the shortcuts. The parser rejected
repeated actors and recognized direction reversals. We checked 64
pilot clauses, substitution after source erasure, and isolated reads
of the actual bytes. A fresh process recomputed every payload, greedy
choice and metric. An independent CPU recount parsed each decoded
sentence and checked both kinds of retrieval. The local tests and
both shared suites passed. No training or closed exam.

Use the [Makefile](Makefile) on the PCI-ordered 3090. Use the F146
open cache with the verified F257 and F259 output directories.
The CPU audit also needs the original open byte streams. The shared
environment used PyTorch 2.10.0+cu128, NumPy 2.4.2 and tokenizers 0.22.2.

```sh
export CUDA_VISIBLE_DEVICES=0
export CACHE=/tmp/tinystories-f146
export OUT=$(mktemp -d)
make test preflight
```

Verify the registered setup metrics before continuing.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Next, initialize these codecs from the trained language reader to
see whether learning to predict words changes the order bias.
