# F617 · Can two summary vectors replace a fresh encoding of four windows?

[Interactive comparison](/home/user/data/research/llm-fundamentals/exp_00617/001_parents/index.html) · [Plan](../tasks/00605-e5-parents.md) · [F616 direct reference](../00616-e5-direct/README.md) · [F615 short pairs](../00615-e5-short/README.md) · [Logs](/home/user/data/research/llm-fundamentals/exp_00617/001_parents/)

**Use the normalized mean for the next similarity tree.** It retrieved
all required sessions on 391/470 LongMemEval questions. Re-encoding
the four original windows gave 390 and the small Transformer gave 388.
There was no reliable accuracy advantage among the three. Averaging
needs neither the original text for that level nor a fitted model.
In time order both child-only methods finished three below direct
encoding, just beyond our planned two-question margin.

**Verified 1 January 2027** · Reproduction tag `exp/00617`. Data at
`76ce7c8d`, model and retrieval at `c5eaab4b`, replay at `d9c81888`,
corrected control at `9b987e47` and interactive page at `b382ca91`.
One fitted model, one training seed, open diagnostic tasks. Scores
describe retrieval of evidence. Only MQAR has a scripted answer reader.

## LongMemEval S

Any needs a hit on at least one required session. All needs every
required session among up to four distinct returns. Count 470 questions
with support, including 14 impossible at this depth. All six methods
still returned records on the 30 requests without evidence. All 500
requests count for work. Each three-level method starts with the same
short windows and has the same 16-group and eight-pair limits.

| Order | Parent | Any | All | Single /170 | Multiple /300 | Retained two-level wins |
|---|---|---:|---:|---:|---:|---:|
| Time | Direct | 454 | 381 | 160 | 221 | 368/382 |
| Time | Mean | 447 | 378 | 155 | 223 | 366/382 |
| Time | Transformer | 450 | 378 | 157 | 221 | 371/382 |
| Similarity | Direct | 451 | 390 | 159 | 231 | 377/392 |
| Similarity | Mean | 452 | 391 | 157 | 234 | 384/392 |
| Similarity | Transformer | 454 | 388 | 159 | 229 | 377/392 |

All six retained over 90% of the complete wins from their own F615
pair search while scoring under half of the short scan's 503,731
vectors. The similarity mean kept 384 previous successes, lost eight
and added seven. The [original flat scan](../00612-e5-retrieval/README.md)
is still competitive at 392 complete with 133,692 comparisons. The
short scan has the highest absolute count at 407. The mean reduces
construction work compared with reading the text again. It does not
establish a faster or more accurate search than either scan.

### Which questions changed?

| Order | Compared with direct | Gains | Losses | Net | Paired 95% interval | Parent cosine | Top group overlap |
|---|---|---:|---:|---:|---:|---:|---:|
| Time | Mean | 10 | 13 | −3 | −12 to +6 | .96381 | 71.5% |
| Time | Transformer | 10 | 13 | −3 | −12 to +6 | .95694 | 69.7% |
| Similarity | Mean | 14 | 13 | +1 | −9 to +11 | .96054 | 65.8% |
| Similarity | Transformer | 10 | 12 | −2 | −11 to +7 | .95911 | 68.2% |

The similarity mean changed 277 of 500 returned lists relative to
direct E5. On 240 it changed the set of addresses. The difference of
one complete retrieval hides substantial changes in available evidence.
Against the mean, the Transformer gained eight and lost eleven complete
retrievals for similarity (net −3, interval −12 to +5) and exchanged
eight each way for time. None of the paired intervals rules out zero.
Our two-question decision margin guides a practical choice. It does
not establish statistical equivalence.

Intervals use 20,000 paired resamples of the 470 question outcomes
with seed 617. They describe variation over questions in this open
sample, with no correction for repeated comparisons. Similarities
are averaged per question over visible parent vectors and then over
all 500 questions. Overlap is shared selections out of 8,000 slots
with direct E5 in the same order. The validation cosine improvement
on TinyStories reversed on LongMemEval in both orders. Closer fits
to the story teacher did not give a better parent on this task.

### Which windows survive the top cut?

Start with each order's F615 complete successes. A session survives
if any of its windows remains. A best window survives when at least
one tied highest-scoring window from the original eight selected pairs
remains. Require this for every required session. Selection of the
best eight pairs from a subset cannot displace a surviving old top-eight
pair. Independent replay verified this invariant.

| Order | Parent | Kept wins with every best window | Lost wins with every session | Lost wins with every best window |
|---|---|---:|---:|---:|
| Time | Direct | 337/368 | 8/14 | 0/14 |
| Time | Mean | 334/366 | 11/16 | 1/16 |
| Time | Transformer | 339/371 | 9/11 | 0/11 |
| Similarity | Direct | 325/377 | 15/15 | 1/15 |
| Similarity | Mean | 337/384 | 5/8 | 1/8 |
| Similarity | Transformer | 336/377 | 12/15 | 3/15 |

Losing a best window is not decisive. The similarity mean still
succeeded on 47 questions where at least one old best window was
gone. A high-scoring window is a retrieval proxy. The labels mark
whole sessions, so we cannot verify what text a reader actually needs.

### Cost on 500 histories

| Order | Parent | Comparisons | Cached query p50 / p95 ms | Mean build ms | Mean returned bytes |
|---|---|---:|---:|---:|---:|
| Time | Direct | 150,105 | .390 / .423 | 15.83 | 43,411 |
| Time | Mean | 150,111 | .410 / .446 | 3.08 | 43,822 |
| Time | Transformer | 150,107 | .447 / .482 | 9.53 | 43,627 |
| Similarity | Direct | 150,112 | .392 / .424 | 49.37 | 51,480 |
| Similarity | Mean | 150,117 | .436 / .474 | 41.76 | 51,332 |
| Similarity | Transformer | 150,115 | .450 / .487 | 47.98 | 51,301 |

Queries score each group summary, then the selected children and
windows. Slight differences come from incomplete groups and pairs.
Builds include organizing the visible snapshot and either looking up
a cached direct parent or actually computing the mean or Transformer
output on the CPU. Direct builds exclude F616's offline 433.7-second
GPU encoding across all inputs. All timings exclude shared E5 query
and leaf encoding. These are one-pass observations in fixed order
with a single CPU thread. They cannot establish end-to-end speed.

All three use the same working arrays, averaging about 6.66 MiB per
LongMemEval history as in F616. This excludes input caches, Python
objects, scratch space and raw text. The direct benchmark cache across
both orders and all panels adds about 1.02 GB including the lookup
index. The learned model uses 1,320,960 bytes of float32 weights shared
across histories. Mean needs neither. A production index that retains
its computed parents has to store those vectors under all three rules.
The upper scan is still linear in the number of windows.

## Other open diagnostics

* All 2,417 MuSiQue returns per method matched the corresponding F615
  pair ranking. All groups open with these short histories. Time found
  632 complete sets, similarity 623. This is a parity control.
* LoCoMo-Plus Cognitive remains weak. Time direct recovered all evidence
  twice in 401 questions. The five other methods did so only once.
* At 256 records, host NoLiMa returned 14/19/16 of 58 with direct, mean
  and Transformer in time order, and 14/15/17 in similarity order.
  On the isolated version the respective counts were 6/8/8 and 3/3/3.
  At 16 records all six had 42 on the host and 18 on the isolated panel.
  Rotating the isolated questions gave one hit for every method at 16.
  At 256 only the chronological mean had a hit, also one.
* MQAR exact copy with evidence tied at 19/24 in time order and 21/24 in
  similarity order. At 4,096 records on the four answerable synthetic
  revisions time recovered 4/3/2 for direct/mean/Transformer, while all
  similarity methods got four. This small difference did not repeat on
  LongMemEval knowledge updates. In both orders direct found 65/72,
  compared with 67/72 for each alternative. The tasks differ.

## What to test next

Add a fourth level to the similarity mean. Combine two ABCD parents
into a summary of eight windows. Open 32 groups of eight, then retain
the current 16/8/4 limits. This gives an upper bound of 119,185 vector
comparisons on these 500 histories, from the sum of `ceil(n/8) + 112`
using each short scan's visible window count `n`. The bound is below
the original 480-token scan's 133,692. Retrieval quality and latency at
that depth are untested. Fixed-depth search would still be linear.

[Warming branches with cached reader keys and values](../../CONTINUOUS_MEMORY.md#warming-up-the-tree-during-reasoning)
is a separate proposal for repeated access while reasoning. This test
had no generative reader or cache of reader attention states.

## What the three parents see

The first two levels and all question vectors come from [F615](../00615-e5-short/README.md).
Each original window has 120 content WordPieces or fewer, with eight
shared. Time orders them by arrival. Group uses the F444 similarity
permutation. Each original pair, AB or CD, is the unit-normalized sum
of its two window vectors. Keep the original singleton for an odd tail.
The grouping remains fixed across all three parents within each order.

* **Direct** uses [F616](../00616-e5-direct/README.md) E5-base-v2 vectors.
  Read up to four original windows as one passage in source order,
  removing only real overlaps and using a separator across gaps or
  different records. The longest input has 487 tokens including wrappers.
* **Mean** adds the two unit child vectors with float64 accumulation
  and normalizes to unit length. This has the direction of their mean.
* **Transformer** sees just those two 768-dimensional child vectors.
  Scale by √768 and project each into 128 dimensions. One pre-normalized
  block has four attention heads and a 256-wide GELU feedforward layer.
  Normalize each output, average the two, project to 768, divide by √768
  and add to the unit mean. Normalize the result. A zero-initialized final
  projection makes the initial model reproduce the mean within rounding.
  No position feature identifies which child came first.

Both child-only methods copy a sole child through unchanged. They give
equal status to AB and CD even if CD contains one short window. All
parents are stored as float32. Only the direct route uses the F616
token table to build the top representation. All three score every
parent, open at most 16, choose up to eight pairs from those children,
then rank up to 16 original windows. Return up to four distinct record
addresses. A tie goes to the earliest original window. No held-out cue
enters parent construction. Only the visible prefix is searchable.

## Teaching the Transformer

One model with 330,240 trainable parameters served both orders. The
only training task was matching frozen E5's parent vector, with loss
one minus cosine similarity. The teacher and the retrieval systems
received no gradient. Training used TinyStories to keep all four
evaluation panels separate from the fit.

* Read the pinned shards in `dev/data/tinystories/TinyStories_all_data`.
  Validation used shard 00. Training started at 02 with 03 available
  if needed. Deduplicate stories by normalized text across both splits.
  Separate them with E5's separator. Use a continuous stream per split
  and cut it into archives of 114,696 IDs. Each produces 1,024 overlapping
  windows. Read 38,969 training and 4,854 validation stories up to the
  last partial story. This differs from session boundaries in retrieval.
* Embed the windows with the F612 E5 revision on one RTX 3090, then
  build direct targets and pairs in both orders. Each archive yields
  256 rows per order. The 64 training archives yielded 32,768 examples
  with 32,766 unique parent payloads. The eight validation archives gave
  4,096 unique payloads. No parent payload crossed splits or matched
  any of the 325,071 F616 inputs by exact token hash. This does not
  rule out shared phrases or prior E5 pretraining overlap.
* AdamW used learning rate 0.0005, weight decay 0.01, batch 256, gradient
  norm cap 1, seed 617 and at most 20 epochs. Validate every epoch,
  stop after three without improvement and keep the best trained
  checkpoint. All 20 completed. Epoch 19 was selected before retrieval.
  Target preparation took 103.9 seconds and fitting took 10.3 seconds.
  We archived the input matrices, training trace and selected weights.

| Held-out TinyStories mean cosine | Before training | Epoch 19 |
|---|---:|---:|
| Direct target, both orders | .97262 | .98930 |
| Time | .97278 | .98850 |
| Similarity | .97246 | .99010 |
| Target rotated by one archive | .89376 | .90257 |

Rotating to an unrelated archive retains substantial cosine, so an
absolute similarity near one is insufficient evidence of retrieval
quality. The selected checkpoint had mean distance from its own output
centroid of .2965, compared with .2789 at initialization. The model
did not collapse to a constant. The comparison tests one level of
composition and one training distribution. Repeated recursive use of
the Transformer remains untested.

## Setup checks and scope

We checked all six source files and the four pinned suite digests.
The F616 direct cache and F615 short cache matched the earlier reports.
Fully opening the top level reproduced F615 on 546 checks covering the
first history for each family and size across all six systems. The
tests include ties, empty inputs, tails, chronological cutoffs,
zero initialization and exchanging children. First-step gradients
were nonzero. The input projection, attention, feedforward and output
parameters all changed. E5 remained frozen.

The first damaged fixture shifted all 20 synthetic parent vectors by
one. In the trained model that put the **second-highest** score over
the target. It stayed in the 16 open groups, so the fixture could
not test a lost route. We stopped before scoring. For the corrected
fixture, swap the target with the lowest score, require the target
to disappear and then require full opening to restore it. Both
combiners passed. No checkpoint, real input, metric or search budget
changed. The initial stop is in `exp_00617/suite.log`.

An independent CPU replay checked all 21,822 rankings across the four
panels, including 2,583 queries per method where every group opened.
All of those matched F615. The two direct methods reproduced F616
on every request. A separate review of the raw logs confirmed the
primary totals and matched changes. Topic tests passed before training
and after scoring. The archived checkpoint and both datasets matched
their hashes. The closed exam stayed sealed.

## Reproduce

[Makefile](Makefile) · [Teacher inputs](../dev/e5_memory/parent_data.py) · [Training](../dev/e5_memory/parent_train.py) · [Parent and search](../dev/e5_memory/parents.py) · [Direct search](../dev/e5_memory/quads.py) · [Mean by time](../dev/e5_memory/mean_time.py) · [Mean by similarity](../dev/e5_memory/mean_group.py) · [Transformer by time](../dev/e5_memory/learned_time.py) · [Transformer by similarity](../dev/e5_memory/learned_group.py) · [Admission](../dev/e5_memory/parent_check.py) · [Tests](../dev/e5_memory/test_parents.py) · [Independent replay](../dev/e5_memory/verify_parents.py) · [Analysis](analysis.py) · [Page](page.py)

Use the [suite setup](../../MEMORY_EVAL.md), pinned TinyStories files,
F612 frozen model and prior reports. To restore missing TinyStories
shards use `venv/bin/python prepare_data.py --download-only` from
`llm-fundamentals/dev`. The topic venv used PyTorch
2.10.0+cu128, Transformers 5.2.0 and NumPy 2.4.2. From the root, with
new destinations and local copies of the two verified caches, run

```bash
base="$HOME/data/research/llm-fundamentals"
work="$(mktemp -d)"
cp -r "$base/exp_00612/frozen_e5" "$work/model"
cp -r "$base/exp_00615/vectors" "$work/short"
cp -r "$base/exp_00616/vectors" "$work/top"
TMPDIR=/dev/shm make -C llm-fundamentals/00617-e5-parents all \
  SHORT="$work/short" TOP="$work/top" MODEL="$work/model" \
  WORK="$work/training" OUT="$base/exp_00617/reproduction"
```

The original used these targets in stages. To reproduce the evaluation
without fitting, copy `parent.pt` and `training.json` from `001_parents`
to a fresh output directory. Run the same command with `setup check
score verify analyze page` in place of `all`. The CPU replay shares
the frozen forward pass, original F444 permutation, F616 payload
reconstruction and suite loaders. It reconstructs pair and group
selection, addresses, evidence scores and comparisons. See
`qualification.json`, the panel logs, `visited.jsonl` and `summary.json`.
The raw training matrices and manifest are archived in
`exp_00617/training`. Checkpoints and logs are outside git.
