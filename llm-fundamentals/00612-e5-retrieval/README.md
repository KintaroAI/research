# F612 · What does a flat embedding search recover?

[Plan](../tasks/00600-e5-retrieval.md) · [Open suite](../../MEMORY_EVAL.md) · [Word index](../00611-associative-memory/README.md) · [Logs](/home/user/data/research/llm-fundamentals/exp_00612/001_flat/) · [Paired results](/home/user/data/research/llm-fundamentals/exp_00612/001_flat/summary.json)

**Flat E5 recovered all required MuSiQue paragraphs on 633 of 2,417
questions, up from 307 with the notebook.** It added 440 successes
and lost 114. On exact key–value copying it fell from 24 to 20 out of
24. Preserve a literal lookup option. Even with every paragraph available,
only 5 of 405 four-hop questions yielded all four links.

**Verified 1 January 2027** · Source `exp/00612` with implementation at
`68b191ba`. This is the retrieval stage of a basic RAG system. The public
panels measure access to evidence. They have no answer generator. No
training, closed exam, private corpus or official leaderboard evaluation.

## What changed

We expected semantic retrieval to help with indirect cues. Replace F611's
word and word-pair notebook with a scan of all visible windows. Both get
exactly the same records, cutoffs, questions and four distinct source slots.
This compares whole retrieval policies. Candidate access changes along with
the representation. The notebook could already propose a complete MuSiQue
chain for 1,580 questions.

* Use frozen [E5-base-v2](https://huggingface.co/intfloat/e5-base-v2)
  revision `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`. Encode the
  original text with the passage or query prefix, pool the last layer over
  nonpadding tokens and normalize to unit length. Use 768 dimensions.
* Split each observation into windows of 480 content WordPieces with
  32 shared at each boundary. Preserve short observations whole. A question
  must fit one window. Each record keeps its original address. A hit returns
  the whole record regardless of which window won.
* Cache only the output for an exact prefixed string. New archives have no
  accessible history. Append observations in order, score only the visible
  windows by dot product and take the best score per record. Break ties by
  earlier original window. Duplicate texts retain distinct addresses.
  No fallback or confidence threshold. No token or vector uses a gold label.
* Compare paired outcomes on the four F611 panels, using seed 610 for the
  local stream. The rotated control uses the question 29 positions away
  among 58 variants, always from a different template family. Keep the
  original archive and target fixed.

## Retrieval results

Any requires one annotated record among the top four. All requires the
entire set. Gains and losses count changes in All on the same questions.

| Panel | Eligible | Notebook any / all | E5 any / all | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| MuSiQue-Ans dev | 2,417 | 2,028 / 307 | 2,273 / 633 | 440 | 114 |
| LongMemEval S | 470 | 436 / 351 | 455 / 392 | 58 | 17 |
| LoCoMo-Plus Cognitive | 401 | 17 / 0 | 26 / 1 | 1 | 0 |
| NoLiMa host lines, 16 | 58 | 10 / 10 | 42 / 42 | 34 | 2 |
| NoLiMa host lines, 256 | 58 | 0 / 0 | 18 / 18 | 18 | 0 |
| NoLiMa isolated, 16 | 58 | 0 / 0 | 16 / 16 | 16 | 0 |
| NoLiMa isolated, 256 | 58 | 0 / 0 | 5 / 5 | 5 | 0 |

**Primary test passed.** MuSiQue All rose from 12.70% to 26.19%, a
13.49 percentage point change. The paired 95% interval was +11.63 to
+15.35 points using 20,000 question-level bootstrap samples, seed 612.
Shared sources and templates limit independence. This describes an open
development set. Exposure during pretraining is unknown.

* MuSiQue two-hop All improved from 266 to 524 of 1,252, three-hop from
  40 to 104 of 760 and four-hop from 1 to 5 of 405. E5 recovered at least
  one supporting paragraph for 381 of those 405. Of 597 questions missing
  a notebook word link to at least one source, E5 got all evidence on 75.
* LongMemEval includes 14 impossible cases requiring more than four sessions.
  Multi-session All rose from 71 to 89 of 121, temporal from 85 to 94 of
  127 and updates from 60 to 69 of 72. The other 30 of 500 questions have
  no source. E5 supplied records on all 30. There is no refusal policy.
* The single LoCoMo-Plus success was an interrupted causal pair. No adjacent
  pair was complete. Returning the last four turns got all 33 adjacent
  pairs in F611. This is a serious limitation for interrupted activities.
* Isolating the NoLiMa sentence reduces short hits from 42 to 16. With
  unrelated questions E5 got 1 at 16 and 0 at 256. The net over rotation
  was +15 then +5. The short signal passed the planned cue check but
  uniform random achieved 16 and 1 on these panels. Fixed early placement,
  sentence style and repeated variants limit any length inference. The
  original host lines change with length.

### Where the 440 gains came from

A [post hoc join](coverage.py) verified the original notebook ranking and
candidate counts on all 2,417 cases. On the 1,580 with complete lexical
candidates, All rose from 307 to 523 with 330 gains and 114 losses.
E5 recovered 35 of the 240 with a shared term but incomplete candidates,
plus 75 of the 597 lacking a term. Thus 330 gains were on cases where
every link was already accessible. A matched-pool rerank remains untested.

### Generated checks

| Input | Notebook all at 16 / 256 / 4096 | E5 all at 16 / 256 / 4096 | Eligible per size |
|---|---:|---:|---:|
| MQAR | 8 / 8 / 8 | 7 / 7 / 6 | 8 |
| Literal and indirect bridges | 1 / 1 / 1 | 2 / 2 / 2 | 2 |
| Revisions | 4 / 4 / 4 | 4 / 4 / 4 | 4 |
| Chains | 0 / 1 / 0 | 1 / 1 / 1 | 3 |
| Constraints | 0 / 0 / 0 | 2 / 2 / 1 | 2 |

The same fixed copy reader returned the exact MQAR value with support on
20/24 versus 24/24. At size 16 it refused all eight empty inputs. These
are small diagnostics. Each archive can have earlier cutoffs. None of the
six missing revision prompts got an empty ranking from E5.

## Cost and checks

Across 366,443 passage occurrences there were 476,273 passage windows.
The 3,613 questions include local, public and isolated cases. The separate
copy pass repeats 24 questions. Exact memoization left 60,045 unique
prefixed strings and 168,533 vectors including queries. The shared cache
uses 493.75 MiB of vector values plus 4.7 MiB of mapping. One active
visible matrix uses 3,072 bytes per chunk plus eight for its owner,
excluding raw text, the shared cache, Python objects and temporary arrays.
For example 4,096 single-window records need 12.03 MiB.

| Panel | Scored windows, total | Mean bytes returned | CPU query median ms | Total snapshot writes ms |
|---|---:|---:|---:|---:|
| MuSiQue | 48,320 | 2,044 | 0.054 | 267 |
| LongMemEval, all 500 | 133,692 | 47,640 | 0.233 | 404 |
| LoCoMo-Plus | 236,501 | 459 | 0.403 | 1,059 |
| Isolated NoLiMa 16 | 928 | 1,030 | 0.051 | 5 |
| Isolated NoLiMa 256 | 14,848 | 1,212 | 0.181 | 60 |

Query times include cached retrieval, ranking and record materialization.
The runner includes output byte counting. Writes include constructing the
visible matrix from the cache. No reader or fresh encoding is timed here.
The notebook reports posting work in different units. On a single RTX 3090
the cache took 4.1 s to gather, 152.9 s to tokenize and 209.7 s to encode
61.35 million tokens including overlap and prefixes. Peak PyTorch allocation
during batched encoding was 504 MiB. A fresh question took a median 5.98 ms
and p95 6.47 ms including tokenization and transfer back. Use the first
eight distinct questions per family or fewer where necessary, one warmup and
five calls each, then take percentiles of the 58 per-question medians.
The median fresh encoding time alone exceeds the observed cached search
medians. This does not measure end-to-end answer time.

The six public file hashes, setup controls, literal cue, changed facts,
cutoffs, duplicate addresses and late windows passed. The last window of
an 840-token planted example scored .826 versus .730 for the first.
All unit vectors were finite. The minimum cosine between 23 fp32 single
calls and their fp16 batches exceeded .999999. So did the 58 singleton
checks against the cache. The checkpoint carried an extra position index
buffer. We verified the generated 0–511 range and checked all trained keys.
The independent CPU ranking implementation matched 3,637 rankings, metrics,
cutoffs, bytes and read counts. It shares the loaders and cached embeddings.
A second reviewer checked all paired logs, input and plugin fingerprints,
the lexical candidate breakdown and both sets of 116 intact and rotated
rankings. The dirty flag records an edit to the suite guide during scoring.
The code fingerprints agree. Both NoLiMa sizes were scored together before
checking whether the short cue control justified interpreting the longer
result. No independent model replication is claimed.

## Reproduce

[Makefile](Makefile) · [Pinned files](../dev/e5_memory/model.py) · [Window encoder](../dev/e5_memory/encode.py) · [Search](../dev/e5_memory/flat.py) · [Inputs](../dev/e5_memory/inputs.py) · [Replay](../dev/e5_memory/verify_flat.py) · [Paired checks](../dev/e5_memory/audit.py) · [Timing](../dev/e5_memory/latency.py)

Use the [suite sources and F611 reference](../../MEMORY_EVAL.md), the
topic venv with PyTorch 2.10.0+cu128, Transformers 5.2.0 and NumPy 2.4.2.
Run from the repository root with a fresh local scratch path and output.

```bash
base="$HOME/data/research/llm-fundamentals"
TMPDIR=/dev/shm make -C llm-fundamentals/00612-e5-retrieval all \
  SCRATCH="$(mktemp -d)" OUT="$base/exp_00612/reproduction" \
  REF="$base/exp_00611/001_reference"
```

The original used `make prepare` followed by `make score verify`. The
archived model and cache are in `exp_00612/frozen_e5` and `exp_00612/vectors`.
Their local working copies were used for timing. Cache matrix SHA-256
`28496547018ae1233914ca7e2ac384137ac1084ee2c66263ebe9aee7cd6c4652`.
The [replay](../dev/e5_memory/verify_flat.py) pins all four full input
digests. Each panel contains the full digest, per-question logs and
paired changes. The root also records timings, metadata and cue swaps.

**Next** · Freeze these exact vectors and compare hierarchical retrieval
against the full scan. Track retained wins and new wins separately.
