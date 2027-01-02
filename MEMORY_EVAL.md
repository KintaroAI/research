# Associative memory evaluation

[Reference run F611](llm-fundamentals/00611-associative-memory/README.md) · [Notebook architecture](CONTINUOUS_MEMORY.md) · [Agent instructions](.agents/skills/memory-evaluation/SKILL.md) · [Code](llm-fundamentals/dev/memory_eval)

**Can a cue recover all the evidence a reader needs, at a known cost?** Start with
the open CPU probes. They work with Python 3.10+ and the standard library from
a clean checkout. No model, GPU, network, existing notebook or closed exam is needed.

```bash
./memory-eval list
./memory-eval check
./memory-eval run --system notebook --system recent
```

The default run covers 12 histories and 42 questions per system at two archive
sizes. A dash means no eligible score. To see answer accuracy too, run the
copy example. An empty memory should make the copy reader refuse every answerable
question. Check the Refuse answerable column or `scores.refused` in JSON.

```bash
example=llm-fundamentals/dev/memory_eval/example.py
./memory-eval run mqar --reader "$example" --system notebook --system oracle --system empty
```

## Choose a test

| Question | Fast probe | Public input and protocol |
|---|---|---|
| Can I recall many arbitrary bindings? | `mqar` with eight queries per history | [MQAR generation and Zoology imports](llm-fundamentals/dev/memory_eval/mqar.md) |
| Can I return with different words? | `bridges` pairs a literal cue with an indirect cue and lexical decoy | [NoLiMa](llm-fundamentals/dev/memory_eval/nolima.md) with 58 paired questions at two sizes |
| Can I follow a revision or say I don't know? | `revisions` asks before, during and after a move | [LongMemEval S](llm-fundamentals/dev/memory_eval/longmemeval.md) with 500 questions including 30 abstentions |
| Can I connect facts in different places? | `chains` has competing paths of two to four steps | [MuSiQue-Ans dev](llm-fundamentals/dev/memory_eval/musique.md) with 2,417 questions |
| Does a past preference change the decision? | `constraints` changes one record and flips the correct dessert | [LoCoMo-Plus Cognitive](llm-fundamentals/dev/memory_eval/locomoplus.md) with 401 triggers, cue retrieval only |

All scores here are **development diagnostics**. Local probes are small and
deliberately transparent. The public adapters use our observation units,
depths and scorer. Use the authors' protocols separately for leaderboard scores.
LoCoMo-Plus needs a judge for response quality. A high retrieval score cannot
establish that a reader respected the constraint.

## Run a comparison

```bash
base="$HOME/data/research/memory-eval"
out="$base/runs/$(date -u +%Y%m%dT%H%M%SZ)-chains-$$"
./memory-eval run chains --sizes 16,256,4096 --seeds 610,611 -k 4 \
  --system notebook --system recent --system random \
  --system llm-fundamentals/dev/memory_eval/example.py --out "$out"
cat "$out/report.md"
./memory-eval compare "$out" recent notebook
./memory-eval compare "$out" notebook llm-fundamentals/dev/memory_eval/example.py --metric any --json
```

The first system after the path is the baseline. The last is the candidate.
`compare` counts changes on exactly matched questions, by default on complete
support. With `--json` it lists the changed case IDs and query numbers.
To compare two saved runs, pass `--other SECOND_DIRECTORY` for the candidate.
The command rejects different input fingerprints, depths or reader specifications.
Check the code and environment separately, especially for model and plugin changes.

Use a fresh output directory for each run. The runner refuses to overwrite
one. Only completed runs have a valid `report.json`. Without `--out` results go
to stdout. Use `--json` for the full machine-readable summary. Runs are serial.
SQLite scratch files go to the local temporary directory. For a faster check on
Linux with ample free memory use `TMPDIR=/dev/shm`. Keep the same storage medium
when comparing latency. Put saved outputs under the data folder.

| System | What it receives or does |
|---|---|
| `notebook` | Existing [word and pair search](llm-fundamentals/dev/reading_clues.py) over a fresh SQLite archive. Uses the whole question as cue. No book label, fact key, note ranking or answer generation. |
| `spaced`, `newest` | Spaced single-word postings or the base index's latest matching postings. |
| `recent`, `random` | Last k records or a uniform sample without replacement. Random uses a separate seed per history in input order from `--random-seed`, default 610. |
| `empty`, `oracle` | No records or the first k gold addresses in chronological order. The oracle uses labels and can reveal answerability. Use it only as a control. |
| `FILE.py` | A trusted Python implementation. The [example](llm-fundamentals/dev/memory_eval/example.py) scans all records for word overlap. |

The [notebook adapter](llm-fundamentals/dev/memory_eval/systems.py) batches writes
between queries. It splits observations at 8,192 characters and ignores blank
chunks. Each chunk indexes up to 192 distinct eligible terms. The query uses up
to 96. The pair directory uses the last 24 indexed terms per chunk. Search
returns up to 32 ranked chunks, then keeps each original address once and returns
at most k **whole records**. Multiple chunks may consume the shortlist.
A LongMemEval session costs much more to read than a single turn. Compare
returned bytes and model tokens as well as k. The notebook can select from text
directly. The F610 versioned fact lookup and note reranking are separate stages.

## Public inputs

The links above include the upstream sources, use conditions, pinned downloads,
checksums and format changes. Prepare the data only once, outside Git. On the
research machine the verified copies are already in the directory below.

```bash
src="$HOME/data/research/memory-eval/sources"
./memory-eval check --sources "$src"
./memory-eval run nolima-fixed --data "$src/nolima" --limit 2
./memory-eval run public --data "$src" --system notebook --system recent
```

The first command checks all six files, the group counts of all 3,434 histories
and gold, dropped-source and refusal controls. The final command checks the
hashes and runs all four public adaptations. It takes several minutes. Use a
named adapter for a small rehearsal. `--limit` requests exactly the first N
histories across the selected input. These need not cover every subgroup.
For NoLiMa length checks use `nolima-fixed`. It isolates the evidence in its
own record and preserves the exact short prefix. The `public` command retains
the original `nolima` host-line test for reproducibility. In F611 unrelated host
words explained all ten short hits. Do not interpret that drop as forgetting.

Individual loaders accept other files in the same format. Identify such runs
by their actual input digest. Do not substitute another release in a reference run.

## Add a system or a reader

Copy [example.py](llm-fundamentals/dev/memory_eval/example.py) to a new file.
Pass its path to `--system` or `--reader`. Loaded Python files execute locally
with your permissions. This is an interface for trusted code, without sandboxing.

1. `create(work: Path)` returns a new system for one history. Observation
   numbers start at 1. The scratch directory is unique and removed after closing.
2. `observe(record: str)` sees one record in order. Optional `flush()` completes
   writes before a read. Optional `close()` releases resources. Never share
   predictions or histories between instances.
3. `ask(question: str, k: int)` returns `{"ranking": [7, 2]}` in best-first order.
   Use at most k distinct visible addresses. An empty ranking is allowed. The
   evaluator rejects duplicate, future, zero, noninteger and over-budget entries.
   A combined system may include `"answer": "Paris"` or `"answer": null` on **every**
   query. Omit the field on every query for retrieval only. Additional optional
   nonnegative integer counts are `candidates`, `reads`, `input_tokens`, `output_tokens`.
4. A separate reader implements `answer(question, hits)`. Each hit is a
   `(number, original_text)` pair. Return a dict with `answer` and optionally
   token counts. Readers run on empty hits too. Keep the function stateless.
   Weights may remain loaded. A cache keyed on the question alone would let
   an oracle answer leak into an empty control. For the optional frozen GPU reader
   see [Qwen setup and limits](llm-fundamentals/dev/memory_eval/qwen.md).

Only observations and current questions are inputs. Case names, groups, support,
answer keys and future records belong to the evaluator. Keep reads side-effect
free. The runner never appends questions, predictions, labels or reader drafts.
Freeze methods before a fresh comparison. Early probes used for design remain open.

## Add a history

Use `./memory-eval run jsonl --data FILE` with one object per line.

```json
{"id":"office-1","records":["Mira works in Rome.","Mira works in Lima."],"queries":[{"text":"Where does Mira work?","at":0,"support":[],"answers":[],"group":"before"},{"text":"Where does Mira work?","at":1,"support":[1],"answers":["Rome"],"group":"initial"},{"text":"Where does Mira work?","at":2,"support":[2],"answers":["Lima"],"group":"updated"}]}
```

IDs are unique. `at` counts visible records. Queries must be in nondecreasing
cutoff order. `support` lists **all** required one-based addresses.
`answers` lists acceptable strings. Empty arrays mark unanswerable queries.
Use `null` for a metric without labels. Multiple valid evidence paths require
a separate scorer. Never publish a partial chain as the required complete set.

## Read the output

* `report.json` groups by dataset, system, archive size and question type.
  Compare matched `digest`, k, reader and seed. The digest includes the ordered
  records, questions, support and answers. Code, plugins and revision have
  separate identifiers. Mixed-size inputs report the range of actual cutoffs.
* `queries.jsonl` logs positions, cutoffs, predicted answers where requested,
  scores, counters and times. Join by dataset, case and index. `first` means a
  relevant top result. `any` accepts one required record in the top k. `all`
  requires every one. `recall` averages the fraction recovered per question.
  `rr` is reciprocal rank of the first hit, zero on misses. Empty and ungraded
  support do not contribute. `too_many_sources` counts unavoidable misses at k.
  `zero_overlap` lists required records sharing no indexed term with the question.
  This diagnostic uses the notebook's vocabulary even for other systems.
* `em` checks an answerable question after case folding and whitespace normalization.
  `em_all` requires a matching answer and all evidence in the ranking. It does
  not prove the answer used the evidence. `em_when_all` is conditional on full
  retrieval. `refused` counts abstentions on answerable inputs. For missing
  evidence, `empty` scores an empty list and `abstained` scores an explicit
  null answer. Only a reader or answering system can earn abstention credit.
* `histories.jsonl` records input bytes, initialization and write time and file
  bytes in the work directory at the end of each stream. `max_file_bytes` is the
  largest such snapshot. In-memory state and model weights are excluded.
  `process_maxrss`, when available, covers the whole process including the
  evaluator (KiB on Linux). Run arms separately for process memory. Query p50
  and p95 include any reader and cold start. Postings, candidates, returned bytes
  and token counts have different units. Unreported counters are unknown.

Before claiming a gain inspect lost as well as gained cases, by subgroup.
Check the reader on the actual task with sufficient supplied evidence and with
none. Check scripts and lexical decoys. Report costs and failures separately.
An answer change after editing a single relevant record is stronger evidence
of memory use than a correct guess. See the [lab checks](LAB.md#before-spending-the-budget).

## Use the frozen E5 reference

[F612](llm-fundamentals/00612-e5-retrieval/README.md) replaces the word
index with a scan of E5-base-v2 passage vectors. A long observation can
have many overlapping windows but occupies at most one of the four
returned addresses. The reader would receive the original observation.
To reuse the archived vectors on CPU from the repository root, run

```bash
export E5_CACHE="$HOME/data/research/llm-fundamentals/exp_00612/vectors"
export OPENBLAS_NUM_THREADS=1
llm-fundamentals/dev/venv/bin/python -B ./memory-eval run nolima-fixed \
  --data "$HOME/data/research/memory-eval/sources/nolima" \
  --system notebook --system llm-fundamentals/dev/e5_memory/flat.py
```

Requires NumPy and the verified cache. It covers the F611 inputs at seed
610, local sizes 16, 256 and 4096 and the pinned public and fixed panels.
A new input requires encoding first. Use the [Makefile](llm-fundamentals/00612-e5-retrieval/Makefile)
with fresh scratch and output directories to build it. The plugin matches
only the current cue and visible observations by the hash of each prefixed
string. Never search across the memoization file. Read counts measure scored
vectors, including repeated occurrences. Query timings exclude the shared
encoder. See the separate single-question timings in F612.

### Compare two summary trees

[F613](llm-fundamentals/00613-e5-tree/README.md) uses the same cache
and [F444 partitioner](llm-fundamentals/dev/recsa_partition.py) with
similarity grouping and chronological grouping. Both summarize the passage
vectors under each node with a normalized sum. For a quick CPU check after
setting `E5_CACHE` as above, run the three systems together.

```bash
tools=llm-fundamentals/dev/e5_memory
llm-fundamentals/dev/venv/bin/python -B ./memory-eval run bridges --sizes 16,256,4096 \
  --system "$tools/flat.py" --system "$tools/group.py" --system "$tools/time_tree.py"
```

At most 16 single-window observations fit without pruning. At 16 the
tree must agree with the scan, although it scores 30 vectors. At 256
and 4096 the trees score 94 and 158. These counts include internal
summaries. Use `reads` for work and `candidates` for windows reaching
the terminal ranker. Several may have the same record address. F613's
`visited.jsonl` lists those distinct addresses. The archive is rebuilt
on each changed snapshot. Retention means the fraction of successful
flat queries still complete after pruning. Additional successes count
separately. Use the [comparison page](/home/user/data/research/llm-fundamentals/exp_00613/001_tree/index.html)
to inspect task-level results and cost.

### Measure one summary level

[F614](llm-fundamentals/00614-e5-pairs/README.md) keeps two levels,
the original windows and one vector per pair. It scores every summary
and opens eight. No higher summary is used. With the frozen cache
configured above, run a small check from the root.

```bash
tools=llm-fundamentals/dev/e5_memory
llm-fundamentals/dev/venv/bin/python -B ./memory-eval run bridges --sizes 16,256,4096 \
  --system "$tools/flat.py" --system "$tools/pair_time.py" --system "$tools/pair_group.py"
```

Count each singleton tail as one summary. At 16 windows expect 24
comparisons with identical flat rankings. At 4,096 expect 2,064
comparisons. [Inspect the coverage curve](/home/user/data/research/llm-fundamentals/exp_00614/001_pairs/index.html)
before replacing the pooling rule. It measures which required
addresses are available to the ranker. Only width eight has final
retrieval scores. Keep the same window pairs when testing another
level. The old balanced tree has many singleton parents near the leaves.

### Reproduce retrieval with smaller original windows

[F615](llm-fundamentals/00615-e5-short/README.md) uses 120 content
WordPieces per window with eight shared, preserving the E5 queries.
Use the same three plugin paths as F614, with a different cache.

```bash
export E5_CACHE="$HOME/data/research/llm-fundamentals/exp_00615/vectors"
```

Check `meta.json` for width 120 and overlap eight. Each row of
`tokens.npy` stores a length followed by original content IDs, except
that queries have placeholder rows. Only the visible records are
addressable. For timing, copy the verified directory to local disk.
Use the [short-window comparison](/home/user/data/research/llm-fundamentals/exp_00615/001_short/index.html)
to separate the effect of splitting from the effect of selecting pairs.
The two widths use identical plugin names. Record the cache hashes
with the input digest to distinguish them.

### Run three levels with direct ABCD summaries

[F616](llm-fundamentals/00616-e5-direct/README.md) reuses the short
windows and the exact F615 pairs. The third level encodes each group
of up to four original windows together in one frozen E5 call. The
two caches are linked by their file hashes. From the root, run a small
comparison with verified local copies or these archive paths.

```bash
base="$HOME/data/research/llm-fundamentals"
export E5_CACHE="$base/exp_00615/vectors"
export ABCD_CACHE="$base/exp_00616/vectors"
export OPENBLAS_NUM_THREADS=1
tools=llm-fundamentals/dev/e5_memory
llm-fundamentals/dev/venv/bin/python -B ./memory-eval run bridges --sizes 16,256,4096 \
  --system "$tools/pair_time.py" --system "$tools/quad_time.py" \
  --system "$tools/pair_group.py" --system "$tools/quad_group.py"
```

At 64 or fewer visible windows both orders must exactly reproduce
their own two-level rankings. At 4,096 windows expect 1,024 top
comparisons plus 32 pair and 16 window comparisons. Count every
occurrence even when its vector is memoized. The top scan still
costs linear work. For fresh data, build both caches first.
The [Makefile](llm-fundamentals/00616-e5-direct/Makefile) includes a
replay that saves distinct source addresses in `visited.jsonl` after
each selection. In the [comparison](/home/user/data/research/llm-fundamentals/exp_00616/001_direct/index.html)
look at retained wins, first missing source, work and construction time.
The same address can survive via a different window.

### Compare direct and recursive parents

[F617](llm-fundamentals/00617-e5-parents/README.md) keeps the same groups,
lower vectors, questions and 16/8/4 search limits as F616. From the root
set the short cache for all arms, the direct archive for `quad_*` and
the selected checkpoint for `learned_*`. Keep `training.json` beside
`parent.pt` for hash verification.

```bash
base="$HOME/data/research/llm-fundamentals"
export E5_CACHE="$base/exp_00615/vectors"
export ABCD_CACHE="$base/exp_00616/vectors"
export PARENT_MODEL="$base/exp_00617/001_parents/parent.pt"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tools=llm-fundamentals/dev/e5_memory
llm-fundamentals/dev/venv/bin/python -B ./memory-eval run bridges --sizes 16,256,4096 \
  --system "$tools/quad_group.py" --system "$tools/mean_group.py" \
  --system "$tools/learned_group.py"
```

Use the `_time.py` variants for chronological groups. The
[Makefile](llm-fundamentals/00617-e5-parents/Makefile) runs both orders
and all panels. The [comparison](/home/user/data/research/llm-fundamentals/exp_00617/001_parents/index.html)
separates parent similarity, overlap of the chosen groups, retention
of the best window previously exposed for each session, and complete
retrieval. Only the first of these is the training target. Direct timings
use saved E5 vectors. The mean and Transformer compute parents during
index construction. Record the checkpoint hash separately from plugin
hashes. `visited.jsonl` comes from independent replay after scoring.

### Compare three and four levels

[F618](llm-fundamentals/00618-e5-octets/README.md) adds one normalized
mean over two groups of four. From the root, use the same short cache
for both trees and a separate long cache for the original flat scan.

```bash
base="$HOME/data/research/llm-fundamentals"
export E5_CACHE="$base/exp_00615/vectors" E5_LONG="$base/exp_00612/vectors"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tools=llm-fundamentals/dev/e5_memory
llm-fundamentals/dev/venv/bin/python -B ./memory-eval run bridges --sizes 16,256,4096 \
  --system "$tools/long_scan.py" --system "$tools/mean_group.py" \
  --system "$tools/octets.py"
```

No fitted parent or direct ABCD cache is needed. Use the
[Makefile](llm-fundamentals/00618-e5-octets/Makefile) for qualification,
all four panels and replay. At 256 **windows** or fewer every group of
eight opens. Require identical rankings to the three-level tree there.
For longer histories, record how many old successes and best windows
survive the top 32 groups of eight, 16 groups of four and eight pairs.
Replay writes these address sets as `octets`, `quads`, `visited` and
their `best_` counterparts in `visited.jsonl`. Charge the full top scan
and all child comparisons. Report timings and snapshot build work
separately. The [comparison](/home/user/data/research/llm-fundamentals/exp_00618/001_octets/index.html)
also includes two archived short-window references.

### Compare retrieval-trained summaries

[F619](llm-fundamentals/00619-e5-routing/README.md) uses the F615 short
windows and three frozen retrieval checkpoints. Run the original
five-way comparison on the local probes from the repository root.

```bash
base="$HOME/data/research/llm-fundamentals"
export E5_CACHE="$base/exp_00615/vectors"
export ROUTE_MODELS="$base/exp_00619/001_routing"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tools=llm-fundamentals/dev/e5_memory
llm-fundamentals/dev/venv/bin/python -B ./memory-eval run bridges --sizes 16,256,4096 \
  --system "$tools/octets.py" --system "$tools/route_b.py" \
  --system "$tools/route_c.py" --system "$tools/route_d0.py" --system "$tools/route_d.py"
```

Keep `training.json` beside `B.pt`, `C.pt` and `D.pt` for hash verification.
A is F618 at width 32. B weights the children. C corrects their mean.
D uses two vectors per node and opens half as many nodes as C. Compare D
with D0, its fixed control, and count every vector scored. The
[Makefile](llm-fundamentals/00619-e5-routing/Makefile) separates training,
the article-held-out depth test, and public scoring with CPU replay.
From the experiment directory, set `OUT` to a fresh directory containing
just the three checkpoints and `training.json` to run `make score verify analyze boundaries`
without training. To regenerate both interactive pages, keep the original
training curves, transfer diagnostics, boundary audit and replay files alongside those
checkpoints and run `make page`. Check the
[depth comparison](/home/user/data/research/llm-fundamentals/exp_00619/001_routing/training.html)
separately from the
[full suite](/home/user/data/research/llm-fundamentals/exp_00619/001_routing/index.html).

Audit partial groups on the real archive lengths. In F619 an unmerged
passage beat every vector at the top of both learned Transformer trees
in 64/64 histories with one remaining window. It reached the top 16 of
a flat search only once. Check the absolute score scale as well as the
ordering at each depth. The diagnostic scans in `make boundaries` are
outside the live budget.

### Diagnose collapse and score drift

[F620](llm-fundamentals/00620-e5-geometry/README.md) reuses the frozen
F619 checkpoints, test data and the F615 cache. With the suite and
weights in place, run the [Makefile](llm-fundamentals/00620-e5-geometry/Makefile)
on CPU from the repository root.

```bash
make -C llm-fundamentals/00620-e5-geometry all OUT="$(mktemp -d)"
```

Use the [comparison page](/home/user/data/research/llm-fundamentals/exp_00620/001_geometry/index.html)
to inspect one method and its matched control at a time. Check
within-history variation and effective dimensions at equal sample
counts. Report query offsets separately from winner changes. Exclude
any partial attention group from the geometry and replay its actual
scores separately. The 16-window diagnostics exhaustively inspect a
level. Their costs do not describe live search. No answer model runs.

### Compare mixed depths and alignment

[F621](llm-fundamentals/00621-e5-repair/README.md) adds a hybrid tree,
a moment penalty and mixed-depth training to the F619 controls. With
the F615 vectors, F619 run and training matrices, F620 reference and
pinned open sources installed, replay the frozen models on CPU in a
new output directory. Leave the reference directories intact.

```bash
base="$HOME/data/research/llm-fundamentals"
saved="$base/exp_00621/001_repairs"
fresh="$(mktemp -d)"
cp "$saved"/{training.json,qualification.json,L.pt,M.pt,L_curve.json,M_curve.json} "$fresh/"
make -C llm-fundamentals/00621-e5-repair setup transfer open geometry audit page OUT="$fresh"
```

Check exact top selections for the hybrid and include both builds.
For learned scores compare the winner among complete groups, the
score of an unchanged passage, its survival through pruning and
the final four records separately. A record can contain many passages.
The two learned variants saw only the first two merges during training.

### Isolate the final pair selection

[F622](llm-fundamentals/00622-e5-middle/README.md) compares averaging (A)
and the F621 hybrid (H) with a version that uses learned scores only
to select quartets (P). Keep **two separate pair representations**.
H and P compute identical quartet vectors from learned pairs. P uses
A's normalized pair vectors only when choosing which leaves to score.

Use the archived F615 vectors, F619 run and test split, F621 reference
files and original open sources. This CPU replay checks their hashes,
including the exact saved F621 traces. From the repository root run

```bash
fresh="$(mktemp -d)"
make -C llm-fundamentals/00622-e5-middle all OUT="$fresh"
```

Inspect `index.html` and `audit.json` in that directory. Check full
quartet identities and earlier work against H, plus pair vectors
against A. Trace former gains and losses separately from outcomes
that changed where both controls agreed. A session still in the
candidate set may already have lost its strongest passage.

### Spend the same search budget at different depths

[F623](llm-fundamentals/00623-e5-budget/README.md) replays the F622
mean tree with one changed width. From the root run
`make -C llm-fundamentals/00623-e5-budget all OUT="$(mktemp -d)"`
with the archived F615 cache and the F615, F618 and F622 controls.
Compare work on all requests, including unsupported ones. In
`audit.json` separate survival of a session, its best three-level
window and its global maximum. Use `overlap.json` to compare the
specific flat successes retained by each tree. Check the counts per
dataset before claiming matched work. Small trees can spend less.

### Test logarithmic insertion and lookup

[F624](llm-fundamentals/00624-e5-growth/README.md) creates one stream
of 131,072 distinct windows from F615 and F619. Use
`make -C llm-fundamentals/00624-e5-growth all OUT="$(mktemp -d)"`
on a local disk with at least 3 GB free. Copy verified artifacts into
the data folder. Check the group of the negative control. A one-step
target swap preserved article identity 149 times in 192. Require zero
article matches for the unrelated control. Verify hashes, prior handles,
charges for every waiting root and original window, and the exact
successes kept at each scale. Report the old and newer panels separately.
Do not treat these constructed window panels as public benchmark scores.

### Predict a missing paragraph embedding

[F625](llm-fundamentals/00625-e5-latent/README.md) fits three
retrieval mergers with a second objective. Use the same F615 vectors,
F619 data and F621 controls. From the root use
`make -C llm-fundamentals/00625-e5-latent all OUT="$(mktemp -d)"`
for a new authorized run. To inspect existing results read
`latent.json` for held-out gap choices, `transfer.json` for independent
depth and live selection, and `open.json` for source retrieval. Verify
the displacement stays in the same article and outside the visible
paragraphs. The predictor is discarded during retrieval. A good
head score or nonzero effective dimension alone cannot qualify search.

### Follow a title from a retrieved passage

[F626](llm-fundamentals/00626-e5-links/README.md) uses the pinned
F612 vectors and MuSiQue pool. Run
`make -C llm-fundamentals/00626-e5-links all OUT="$(mktemp -d)"`
from the root. Freeze `ranks.jsonl` before reading evidence labels.
Inspect `summary.json` for paired gains and hops, `audit.json` for
the independent replay and `index.html` for individual examples.
Preserve entrants and displaced addresses when damaging the links.
Keep paragraph IDs distinct even if titles repeat. All candidates
are present. This test cannot establish archive-scale cost or answers.

### Read an E5 transfer with frozen Qwen

[F627](llm-fundamentals/00627-e5-reader/README.md) stores one frozen
event before presenting a question and teaches a five-position
transcription interface. Use its Makefile in a fresh output directory
with F590 and F612 weights. Inspect `pilot.json` and the allowed tasks
in `qualification.json` before reading `test.json`. Check distinct
pair clusters, actor swaps and tied top tokens. Reload the adapter
for exact decisions and use `audit.json` for the independent tally.
The earlier city task failed on raw text. No city test is admitted
by that run.

### Intervene on a generated intermediate

[F628](llm-fundamentals/00628-e5-bridge/README.md) checks how the
frozen reader uses its own generated name in a second turn. The
`check` target stops on the failed original control. Run `stopped`
on the same directory to verify the saved pilot. Do not treat the
absence of a main score as zero recall. Check both display orders
and preserve the original owner answers in the intervention log.

### Ask about the generated name

[F629](llm-fundamentals/00629-e5-explicit/README.md) changes the
second turn in F628. Use the archived F627 and F628 results, and
run the F629 Makefile with a fresh output directory. The program
decodes the actual model token, even for empty memory. Inspect
`index.html` for the contrasts and `audit.json` for both-step
and final-only decisions. Require a loss after changing the first
answer and its later occurrence. Keep this operation distinct from
autonomous question generation.

### Compare internal direction with actual answers

[F630](llm-fundamentals/00630-e5-prefix/README.md) trains four
continuous positions from paired teacher states. Use the F627
archive and the F630 Makefile. Check `teacher.json` for directional
signs across colors and `test.json` for the actual owner answers.
Always compare them with the independently checked `audit.json`.
A perfect sign requires the partner and teacher state. The reader
only sees one prefix. Report both results.

### Compare indexed RAG with online trees

[F631](llm-fundamentals/00631-e5-graph/README.md) uses the frozen
F624 vectors and a pinned hnswlib archive. Its Makefile requires
Linux x86-64 with AVX2. Search work comes from the distance callback.
Verify `audit.json` and all eight snapshots. Compare retained exact
hits, total successes and overlap separately. Include the full build
once per alternative. Average lookup work alone can hide the cost
of learning a new neighborhood.

### Test equal work after moving targets

[F632](llm-fundamentals/00632-e5-dual/README.md) rebuilds both F624
forests with different placements of identical vectors. Verify exact
top-four membership under the new tie keys before comparing routes.
Count duplicate leaves during fusion. Check `replay.json` and
`audit.json` and inspect `summary.json` for paired wins across
placements. Separate one-cue and all-cue figures. The two dispersed
orders share most local neighborhoods.

### Allocate one extra search in a pair

[F633](llm-fundamentals/00633-e5-second/README.md) reads the
verified F632 traces. Keep the first scores and past state available
when deciding on a second search. Inspect `permissions.npz` and
`audit.json`. Score the same retained hits, their incremental
denominator, the cost of maintaining both indexes, and the hindsight
upper bound for the specific group. Compare to both the mean of
a fair coin and a seeded coin.

### Compress passage vectors

[F634](llm-fundamentals/00634-e5-codes/README.md) uses the F619
training split and original held-out pools. Run the numbered Makefile
with a fresh OUT. Reproduce all exact rankings, test displaced cues and
verify packed payloads independently before interpreting hits. Retain
the codebook hash. Compare each residual against the same precision
without a book. Charge decoded working memory and any reopening of
originals separately.

### Read a compressed transfer

[F635](llm-fundamentals/00635-e5-rolecodes/README.md) takes
the F627 event archive and the F634 codebooks. Qualify the original
reader, check the same stored record answers the same way, then count
collisions, old successes and the roles that fail first. Use the panel
intersection and distinguish repeated panels from distinct events.
Keep the direct token byte count beside the compressed alternatives.

### Check compatibility after reader updates

[F636](llm-fundamentals/00636-e5-drift/README.md) uses the F627,
F634 and F635 archives. Keep both old and new inputs pinned. Before
any update, verify new text eligibility, the wording and name split
and room to learn. After the change, verify new acquisition, paired
old-panel survival and recovery by reloading the original reader.
Use the crossed name and verb probes to distinguish generalization
from a change of vocabulary. Report the cost of retaining a version.

### Preserve a fixed readout with old activation statistics

[F637](llm-fundamentals/00637-e5-moments/README.md) saves a
second moment of old hidden activity with the bias appended.
Test the exact mean squared output change on training inputs against
the penalty calculated from the matrix. Verify fitting needs only the
statistic and incoming training records. Keep the features frozen.
Check novel acquisition and retention on unseen old pairs separately.

### Read the stored words with one shared vocabulary

[F638](llm-fundamentals/00638-e5-lexical/README.md) uses F637
checkpoints. Select nearest training tokens before any questions and
compare the unrestricted answers with the matching continuous reader.
Test against a pooled list, rotated names and the unprotected fit.
Keep vocabulary coverage explicit and record which successes survived
both compression and later learning.

### Bound an index during construction too

[F639](llm-fundamentals/00639-e5-cap/README.md) tests a cap on both
traversal and updates. Apply the same traversal to stock and cheaper
graphs, verify each operation and recompute stored distances. Report
maintenance, scored queries, non-scoring work, snapshot costs and
clipped traces separately. Check changes of arrival order.

### Move the same targets to a different position

[F640](llm-fundamentals/00640-e5-placement/README.md) uses the
F632 order hashes and the F639 stock and cheap graph controls.
Recheck the flat answer sets, damage address translation and compare
all insertions plus endpoint reads separately per order. Count common
successes and keep linked cases separate.

### Detect shared token embeddings before testing a reader

[F641](llm-fundamentals/00641-e5-vocab/README.md) blocked on exact
token recovery. Compare the original IDs, raw vector bytes and
close cosine scores. Preserve the full eligibility list. Keep
question tests stopped when any required self-match is missing.

### Check whether graph connectivity changes actual recall

[F642](llm-fundamentals/00642-e5-edge/README.md) protects an
alternate path during eviction. Compare identities before and after
replacement, and count ID tests as well as similarities. Check whether
missing targets actually lacked incoming semantic links.

### Test the teacher and the small fit before transfer

[F643](llm-fundamentals/00643-e5-continue/README.md) missed its
training floor despite a large fall in KL. Check individual roles,
verbs, complete panels, damaged targets and reader fidelity. A
different wording may fail even on the original text.

### Check reader behavior and cosine margins independently

[F644](llm-fundamentals/00644-e5-canonical/README.md) recovered
all input bytes and resulting logits but stopped on two near ties.
Use the original token IDs for literal reconstruction. Compare direct
scores to the reconstructed vector and a displaced control.

### Separate the benefit of another read from the route it takes

[F645](llm-fundamentals/00645-e5-expand/README.md) improved three-
and four-source retrieval under both policies. Hold trigger, victim
and candidate pool fixed for damaged controls. Count the different
sets between routes, repeated title pairs and protected capacity.

### Vary a detail that should leave the answer unchanged

[F646](llm-fundamentals/00646-e5-acquire/README.md) first reached
the repeated-example floor at 1,024 steps. A color change erased
complete panels at that step. Track all checkpoints and require
both individual answers and whole groups under the nuisance change.

### Cross name and verb groups before claiming composition

[F647](llm-fundamentals/00647-e5-certify/README.md) passed on the
original groups with the full ordinary vocabulary. Only one of the
two new combinations passed. Report both names, exact wording,
direction and answer panels separately.

### Compare variation in training against the original condition

[F648](llm-fundamentals/00648-e5-colors/README.md) improved unused
colors at a cost on red. Keep compute, questions and pairs matched.
Report panel identities and ties as well as accuracy.

### Keep already explored results out of the waiting list

[F649](llm-fundamentals/00649-e5-pending/README.md) reproduced each
prior decision before continuing. Use a displaced priority control
at matched scores, count queue work, and label lost paths offline.

### Separate lost identity from changed action words

[F650](llm-fundamentals/00650-e5-actors/README.md) restored one set
of slots before either question. Compare repairs per originally
corrupted position and report opposite-owner answers on reversals.
Mark uses of the true words as diagnostics.

### Preserve actor cues with a second path to the output

[F651](llm-fundamentals/00651-e5-identity/README.md) used both the
stored E5 vector and the original hidden features. Include their
cross terms in the old moment. Compare shuffled new coordinates
by example and reversed features at inference. Count all parameters.

### Compare deferring a link to reordering the same neighbors

[F652](llm-fundamentals/00652-e5-deferred/README.md) changed the
allocation of graph scores. A within-list reorder controls the
interrupted last expansion. Count actual uses of a rescue path
before claiming that fallback works.

### Check all candidates before compressing a fixed name readout

[F653](llm-fundamentals/00653-e5-folded/README.md) separated full
vocabulary verification from combining the name projection and
normalized choices. Require every ID, score margin and reader top
two. Count both the preparation cost and later multiplies.

### Verify persistence on the same cases

[F654](llm-fundamentals/00654-e5-persist/README.md) resumed both
optimizers with the same phase and counted panels persisting across
observations. Report overlap, additions and losses even if the total
improves. Label how often performance was sampled.

### Track a changing full-search reference

[F655](llm-fundamentals/00655-e5-walk/README.md) compared saved graph
snapshots with visible exact lookups. Charge prior insertions once.
Track common hits, losses and recoveries. Count exact answers that
disappear as other records arrive.

### Combine people from different updates

[F656](llm-fundamentals/00656-e5-mixed/README.md) crossed both casts
and changed one name at a time. Require matched complete panels across
wordings. Count both answers correct on substitutions, including cases
where the unchanged person remains the answer.

### Separate tree construction from cuts

[F657](llm-fundamentals/00657-e5-stages/README.md) keeps the input
to each model familiar by constructing both complete trees. Replay
the reachable descendants for each score choice and check that
per-request changes over all orders add to the endpoint difference.

### Check a compressed graph

[F658](llm-fundamentals/00658-e5-quant/README.md) crosses construction
and search precision. Preserve ordered links when changing the score
bank. Replay unreachable and ranked-out targets separately. Verify
standalone restoration and report the expanded allocation.

### Identify what prevents a second repair

[F659](llm-fundamentals/00659-e5-slots/README.md) crosses the second
read and the slot that may change. Keep same-title siblings separate.
Resample repeated links as well as whole archives. Compare possible
repairs before and after requiring a cue in the chosen read.

### Withhold pairings within a familiar cast

[F660](llm-fundamentals/00660-e5-held/README.md) retains every person
and recombines partners. Separate updates, normalization and earlier
probes. Require both participant orders, questions and verbs at once.

### Stress compact keys with placement

[F661](llm-fundamentals/00661-e5-orders/README.md) translates local
addresses exactly once. Apply the same raw eligible mask in each order.
Count individual floors, common cases and how many losses still occur
with exhaustive search on decoded keys.

### Recover an event from a cue

[F662](llm-fundamentals/00662-e5-cues/README.md) makes each cue unique
within an archive and balances sixteen answers across archives.
Check the first record, coverage at four and correct answers with
the right evidence. Test role reversal, collisions and empty keys.

### Compare six-bit graph storage and live allocation

[F663](llm-fundamentals/00663-e5-six/README.md) preserves the raw
support mask under all four orders. The viewer compares every query
and distinguishes unexplored targets from final ranking losses.
Check a standalone round trip before measuring deployed bytes.

### Vary partners

[F664](llm-fundamentals/00664-e5-partners/README.md) fixes each
person’s exposure within a cycle. Audit pair exclusions before
training and score both roles, including the repeated-answer shortcut.

### Check the known side of a cue

[F665](llm-fundamentals/00665-e5-confirm/README.md) keeps four E5
candidates and checks the known participant before reading the other
one. Compare a displaced match, the wrong role and the last match.
Keep address errors separate from final reader errors.

### Remove the source

[F666](llm-fundamentals/00666-e5-absent/README.md) removes an unrelated
distractor on one side and the source on the other. Recompute the four
best after each deletion. Score the two outcomes separately and jointly.

### Verify a second detail

[F667](llm-fundamentals/00667-e5-colorcheck/README.md) keeps the same
four candidates and known-role answer. Verify the extra attribute
against the originals, then test missing records and a switched value.
Treat a perfect attribute in a fixed slot as a favorable condition.

## Check one event summary before search

Use [F674](llm-fundamentals/00674-event-confirm/README.md) for a controlled check on a supplied node. See [the campaign](EVENT_SUMMARIES.md) for the frozen thresholds. The model writes before any question. Cross mention order with direction, keep backgrounds fixed, and report exact triples, all-four success and matching separately. A weak retrieval score leaves a faithful event eligible for a later combination.

Reproduce with `make -C llm-fundamentals/00674-event-confirm all OUT=/fresh/confirm` using the listed archives and a new directory. The full command fits two heads. To recount existing cut diagnostics without training, copy `confirm64.npz`, `fresh/answers64.npz`, `boundaries.npz` and `boundaries.json` into a scratch folder preserving paths, then run `PYTHONPATH=llm-fundamentals/dev llm-fundamentals/dev/venv/bin/python -m event_memory.provenance /scratch/folder`. Inspect `provenance.json`. Count each copied word against its actual occurrence. Check all eight shifts and whether the writer can hold two transfers. For any new method, reserve new confirmation pairs before optimizing it.

## Check overlapping summaries

Use [F675](llm-fundamentals/00675-event-windows/README.md) to change window placement while holding the F674 writer fixed. Use [F676](llm-fundamentals/00676-event-duo/README.md) to compare one shared path with two actual occurrences. At each level keep stable source coordinates for any duplicate key, and count what they cost. Rebuild ancestors and every shared view when hiding a target. With [F677](llm-fundamentals/00677-event-spacing/README.md), compare the exact same generated windows before and after changing rank. Count whether each required event fits, whether it was proposed, and whether it survived.

The CPU-only checks take archived outputs. From `llm-fundamentals/dev` run `venv/bin/python -m event_memory.window_audit PRIOR WINDOWS`, `venv/bin/python -m event_memory.duo_audit PRIOR DUO` or `venv/bin/python -m event_memory.spacing_audit SPACING`. Use the F674 through F677 archive directories in order for `PRIOR`, `WINDOWS`, `DUO` and `SPACING`. Each report links its archive. These open panels have informed design. Keep search and natural-text claims separate.
