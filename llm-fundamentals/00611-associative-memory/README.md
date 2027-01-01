# F611 · Can the notebook find every record a reader needs?

[Try the suite](../../MEMORY_EVAL.md) · [Inspect a return and change the question](/home/user/data/research/llm-fundamentals/exp_00611/001_reference/index.html) · [Plan](../tasks/00599-memory-evaluation.md) · [Original logs](/home/user/data/research/llm-fundamentals/exp_00611/001_reference/) · [Independent replay](replay.py)

**The notebook found at least one supporting paragraph on 2,028 of 2,417
MuSiQue questions. Only 307 had the whole chain in the first four.** Search
had seen all the required paragraphs for 1,580 questions before ranking.
That leaves 1,273 opportunities to improve selection within the same pool.
On questions without a word in common with the required record, the current
index has no way to propose it.

**Status** · Reference verified on 1 January 2027. Source for reproduction
`exp/00611` with implementation at `3fe73a09`. Open development diagnostics.
No training, weight changes or access to the closed exam. These counts describe
source retrieval. The optional reader checks below use synthetic cases only.

## What was held fixed

[F610](../00610-memory-pickup/README.md) used an activity hint and scored
notes with a frozen model. Here we test the unhinted search that decides
which records a reader might see. We expected exact bindings to be easy
and wanted to expose failures on indirect cues and multi-step paths.

Each history starts with a fresh archive. Send records in order. At a
question, expose only its text and the prior records. Never write a prediction
or answer into the archive. Rank up to four distinct record numbers. Compare
the existing word and pair directory, the four most recent observations and
a uniform sample without replacement. Seed 610 for the local generator and
a separate stream seeded at 610 for the random control. Same questions, time
cutoffs and depth across systems. No extra routing hints or gold labels. Source passages retain speaker names and roles.
No model ranking, notes or structured fact lookup. The answer keys and
positions are evaluator-only, except in explicitly labeled oracle controls.

**Any@4** requires one supporting record. **All@4** requires every annotated
record and is the primary measurement. Missing-answer cases have no retrieval
target. Each question counts once within its group, including misses and
targets too large for k. The retrieval units are paragraphs, lines, sessions and turns. Comparing raw percentages between these tasks would obscure the
different archive sizes, costs and label requirements.

## Reference measurements

| Input | Eligible | Notebook any | Notebook all | Recent all | Random all |
|---|---:|---:|---:|---:|---:|
| [NoLiMa](../dev/memory_eval/nolima.md) · 16 host lines | 58 | 10 | 10 | 14 | 16 |
| NoLiMa · 256 host lines | 58 | 0 | 0 | 0 | 1 |
| NoLiMa · isolated target, 16 records | 58 | 0 | 0 | 14 | 16 |
| NoLiMa · identical prefix, 256 records | 58 | 0 | 0 | 0 | 1 |
| [LongMemEval S](../dev/memory_eval/longmemeval.md) · sessions | 470 | 436 | 351 | 18 | 15 |
| [MuSiQue-Ans dev](../dev/memory_eval/musique.md) · paragraphs | 2,417 | 2,028 | 307 | 47 | 46 |
| [LoCoMo-Plus Cognitive](../dev/memory_eval/locomoplus.md) · turns | 401 | 17 | 0 | 33 | 0 |

**NoLiMa failed a setup check for length comparisons.** The host line changed
with relative placement. Every short hit matched “been” on the unrelated
part of line 5 or 9. No inserted sentence itself shared an indexed term with
its question. The host-line drop says nothing about forgetting. Keep the
negative result. In the [additional control](check_placement.py) the sentence
occupies its own record and the first 16 records are identical across sizes.
The result is already zero at 16. Check that a new method can recover those
associations before interpreting any longer run. An unusual record can
stand out and an always-early policy can exploit the new placement. There
are 58 variants per size sharing just 16 template and test groups, with only ten
distinct record positions at the short size and in both fixed archives. The two panels use the same tasks.

**LongMemEval** gave all required sessions on 60/72 knowledge updates,
85/127 temporal questions and 71/121 multi-session questions. Four slots
cannot hold the five or six sessions needed for 14 questions. The notebook
returned something on all 30 unanswerable questions. No reader was asked to
abstain. Having the session does not show that an answer follows an update.
We retain both speakers and calendar dates in file order. Clocks sometimes
reverse within a day. A full session may exceed the optional reader's input
limit by itself.

**MuSiQue** fell from 266/1,252 complete pairs to 40/760 three-hop chains
and 1/405 four-hop chains. Relative to recency, the notebook gained 295
complete chains and lost 35. Each four-hop question needs all four slots.
The inputs provide candidate paragraphs already. This tests selection in
a small supplied collection.

**LoCoMo-Plus** requires both cue turns. The 33 recency wins were precisely
the 33 adjacent cases. All methods missed complete support on all 368
interrupted cases. One turn might sometimes suffice for a human. The suite
leaves response quality ungraded.

### Where the evidence disappeared

[Rebuild the candidate pool](replay.py) with a separate in-memory search.
Each count requires all sources to survive the indicated stage.

| Input | Eligible | Indexed word on every source | Proposed | Proposed and fit in four | Returned |
|---|---:|---:|---:|---:|---:|
| LongMemEval S | 470 | 450 | 448 | 435 | 351 |
| MuSiQue | 2,417 | 1,820 | 1,580 | 1,580 | 307 |
| LoCoMo-Plus | 401 | 19 | 4 | 4 | 0 |

For MuSiQue, 597 questions lacked a word link to at least one required
paragraph. The limited posting reads excluded another 240. Ranking lost
1,273. A better ordering alone cannot recover those first 837. In LoCoMo-Plus
the main failure occurred before ranking. A new system can follow a link from
one record to another or use different cues. This table is specific to one
global lexical search.

## Setup and answer checks

* Ran the CPU tests and verified SHA-256 for six files. The four public
  adapters produced 3,434 histories in the planned groups. All eligible
  sources through the scorer gave complete recall. Dropping one broke
  complete recall. Supplied answers matched and explicit abstentions passed
  only on missing cases. These scorer checks do not qualify a reader.
* Used the first two cases per public adaptation to exercise the interface.
  The open baseline includes those cases. An early fixture review exposed
  an accidental shared verb and a constant four-hop answer. The final tests
  check all indirect cues, vary codes and include a competing complete chain.
* At 16, 256 and 4,096 records the [external MQAR adaptation](../dev/memory_eval/mqar.md)
  found all eight bindings at each size. A reader that copies a matching value
  answered 24/24 with the notebook and 0/24 with empty memory. It refused all
  24 empty requests. Queries saw 8–15, 8–208 and 8–2,917 records respectively.
  These are three seeded streams. There is no claim of learned recall or
  dependable memory at a specific delay.
* On the other generated probes the notebook returned all four answerable
  revision targets at every size. The latest record came first on update
  questions, but the top result missed the historical request. It found
  the literal cue and missed the indirect one at each size. It found a
  link on all nine chain queries and every link on just one. Neither
  dessert constraint was recovered at any size.
* The [optional frozen reader](../dev/memory_eval/qwen.md) used one RTX 3090
  and the existing Qwen2.5-3B-Instruct checkpoint. Early wording tests produced
  sentences that failed strict exact match. We added a fixed formatting example
  before the interface check. Given “Joana toured the Acropolis yesterday” the
  reader answered Joana on both the literal and indirect questions. Empty
  evidence gave two refusals. Notebook search returned that line for the
  Acropolis cue and a guidebook decoy for Greece. The reader answered
  correctly once and refused the other. This is a two-question interface
  check, with [six recorded responses](/home/user/data/research/llm-fundamentals/exp_00611/003_reader_interface/queries.jsonl).
  It cannot qualify Qwen for the public tasks.

## Costs

Observed on one CPU process using SQLite in `/dev/shm`. Read counts are
posting entries, candidates count unique chunks and bytes cover the full
records returned per query. Means include missing questions. Query times
include construction of the hit list and omit evaluation. File size is
the largest final SQLite archive in the group. RAM and weights are separate.

| Notebook | Reads | Candidates | Returned bytes | Median ms | p95 ms | Max file KiB |
|---|---:|---:|---:|---:|---:|---:|
| NoLiMa 16 · host | 1.4 | 1.4 | 510 | 0.26 | 0.30 | 108 |
| NoLiMa 256 · host | 8.4 | 8.4 | 752 | 0.79 | 0.87 | 1,276 |
| LongMemEval S | 41.8 | 27.9 | 50,147 | 9.24 | 15.69 | 2,404 |
| MuSiQue | 41.8 | 16.7 | 1,895 | 1.70 | 2.54 | 400 |
| LoCoMo-Plus | 72.1 | 45.0 | 667 | 2.68 | 4.24 | 3,576 |

In the original public run the whole process reached 74,796 KiB peak RSS.
The recent and random controls request positions without storing an index.
The harness supplies their text, so zero scratch files do not imply free
memory. A session is split every 8,192 characters for indexing. The first 192
eligible distinct words per chunk can enter the index. Search reads up to 192 postings,
scores all candidate chunks, keeps the top 32 and deduplicates record IDs. This is a bounded retrieval diagnostic. It does not demonstrate
runtime scaling of a complete reasoning model.

## Reproduce

Follow the [command](../dev/memory_eval/cli.py) through the
[chronological runner](../dev/memory_eval/run.py), [notebook adapter](../dev/memory_eval/systems.py)
and [scorer](../dev/memory_eval/metrics.py). See the [participant example](../dev/memory_eval/example.py),
[input schema](../dev/memory_eval/schema.py) and [matched comparison](../dev/memory_eval/compare.py).

Start with the [guide and pinned files](../../MEMORY_EVAL.md#public-inputs).
From this directory, choose fresh output directories.

```bash
root="$HOME/data/research/llm-fundamentals/exp_00611"
out="$root/reproduction-$(date -u +%Y%m%dT%H%M%SZ)"
TMPDIR=/dev/shm make all OUT="$out"
../../memory-eval compare "$out/public" recent notebook
# Optional GPU check and offline browser view
make reader OUT="$out" READER_OUT="$out/reader"
make page OUT="$out" READER_OUT="$out/reader"
node page_test.cjs "$out/index.html"
```

The [Makefile](Makefile) runs the checks, three initial panels and isolated
placement control. [verify.py](verify.py) checks logs and scores independently.
[replay.py](replay.py) shares input loaders and the ignored word list. It
reconstructs token extraction, posting schedules, candidates and rankings
without the production database. The first three panels matched all 10,539
responses. The isolated control adds 348 responses checked against labels,
position budgets and both baselines. The optional browser check uses Playwright.

The [first run](/home/user/data/research/llm-fundamentals/exp_00611/qualification.log)
used `ce4be38d`. A [second clean run](/home/user/data/research/llm-fundamentals/exp_00611/repeat.log)
at `e044213c` after reporting changes reproduced every non-timing field of
the history and query logs. The isolated control was added at `8f31465f` and
also matched across two runs. The [full clean release run](/home/user/data/research/llm-fundamentals/exp_00611/release.log)
at `3fe73a09` took 5 min 25 s including the source checks, four panels, log
verification and independent replay. All 10,887 query rows matched the first
run after excluding timings. These are software replications on identical data. Each report records the input digest, code digest, invocation and
visible cutoffs. No independent held-out gain was measured.

## Next test

On fresh open chains, keep the original candidate pool fixed and compare
the current ranking with a second selection guided by a link in the first
record. Match returned bytes, candidate inspections and compute to a
second lexical pass and to shuffled links. Check All@4 and losses on simple
facts. Separately qualify indirect cues at short range before trying to
extend context.
