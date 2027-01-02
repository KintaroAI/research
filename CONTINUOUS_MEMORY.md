# Returning to an interrupted activity

[Resume](REUSABLE_PREDICTORS.md#where-to-resume) · [Earlier frozen reader tests](FROZEN_MEMORY.md) · [All eight studies](/home/user/data/research/2027-01-01-continuous/index.html)

We want one live context. As observations arrive, write records with
their original evidence. When the question changes, use an answer to
find the next record. Keep earlier versions accessible. The practical
test is to restart, inspect the evidence available at the time and
change a relevant event to see exactly which answer changes.

## Continuous recall in one stream

**Proposal · 1 January 2027.** What if remembering were always part
of predicting what comes next, even when nobody asks a question?
Keep one chronological working context. Interleave external text,
video and audio with recalled material and the model's own questions,
predictions and conclusions. Give each item an origin and a time.
An old event has both a time when it happened and a time when it
came to mind.

1. **Predict.** The Transformer sees the current mix and predicts
   what will happen next. New observations keep arriving while it
   thinks. Retrieval can return nothing.
2. **Recall.** Use the evolving context as a cue for a small, ongoing
   search of the past. A remembered summary can be useful on its own.
   A new question or tentative conclusion can steer the next lookup
   toward another summary, a neighboring event or an exact detail.
   This can continue through a quiet interval with no new external input.
3. **Shift attention.** Let the focus move between what is happening
   now and what the model is trying to remember. Closing our eyes to
   concentrate suggests an experiment in temporarily reducing the weight
   of visual input. Incoming events can still be recorded. This is an
   analogy for a control we could test.
4. **Decide what to write back.** Store new observations and useful
   results of reasoning. Whether to store the recall itself is open.
   One option strips all recalled tokens. Another keeps a few high-level
   tokens describing what came to mind, when and why, with a pointer
   to the original. That could help the next lookup recover an association
   the original event lacked. A third option keeps the whole recall as a
   comparison. In each case keep inferences tentative and distinguish
   remembering something again from observing it again.

For example, a reader hears a place name while cooking. It brings back
a scene from a book. The question “Who else was there?” brings back an
earlier meeting. The reader realizes two characters may have met before
the opening chapter. Save that hypothesis with links to the two scenes.
Even without a new conclusion, the association between the spoken place
name and the earlier meeting might be worth a few tokens. Leave both
scenes at their original dates. A later chapter could disprove the
hypothesis.

**First test for later.** Interleave two activities and interrupt one
midway. At equal search and context budgets, compare recall prompted
only by an explicit question, ongoing recall from external cues, and
ongoing recall that reasoning can steer. Check the next prediction,
time to recover the relevant facts, and response to a later correction.

**Separate test of what to keep.** Hold the retrieval rule fixed.
Compare no recall tokens, a few high-level tokens and the full recalled
content under the same storage budget. After an interruption, give a cue
that appeared only at recall time. Can the model find the original event
again? Measure recovery, bytes added and how often one repeated memory
crowds out other useful records. Recall the same source ten times, then
contradict it with a new observation. The recall history may grow, but
there is still only one original source. Check whether the model accepts
the correction even when past recalls paraphrase the original.

The current notebook keeps drafts outside the journal. These proposals
would let selected conclusions persist separately from
observations. [Warming up the tree](#warming-up-the-tree-during-reasoning)
could reduce the cost of returning to a branch.

## What runs when an activity resumes

```text
passages ──→ append originals ──→ word and word-pair indexes ─┐
                  │                                          │
                  └─ optional background notes per passage    │
                                                            ↓
returning fragment + optional book ────────────────→ short list
                                                            │
               optional frozen reader ranks notes ←──────────┘
               then reopens promising originals
                                 ↓
question + one selected passage + up to four facts ──→ one active context
                                              ↑
dated updates ──→ fact history by subject and field ─┘
```

Both kinds of observation use the same clock. Pin a cutoff when the request
starts. New observations may arrive before it finishes. A later request sees
the updates. The optional reader never trains on them. It can choose between
two supplied people and follow the selected name to a recorded field. The
[context builder](llm-fundamentals/dev/reading_context.py) can ask for
clarification when selection fails. A model draft stays outside the journal.

[F610](llm-fundamentals/00610-memory-pickup/README.md) tested a supplied
book, a shortlist of 16 and four reopened originals. A note can help order
the list only after a passage enters it. The [associative memory suite](MEMORY_EVAL.md)
tests that first stage without a book by default. Run
`./memory-eval run chains --system notebook --system recent` and compare
finding any link with finding every link.

## Try it in one command

From the root, run `./memory --demo`. This CPU example uses a temporary
notebook. The fishing story is observation 1. A fact puts Lily in
Boston at 2. Intervening activities include another story about Lucy.
An update at 6 puts Lily in Chicago. Ask at 1 and the notebook asks for
the missing city. Ask at 5 after closing and reopening and the earlier
evidence is still available. The example supplies the key Lily. Use
`./memory --demo --reader` to let the frozen model choose between Lily
and Lucy and draft an answer. The reader needs the study environment
described [below](#optional-frozen-reader). The demo discards its
temporary notebook. Neither option sends observations to a service.

[Step through the notebook](/home/user/data/research/2027-01-01-continuous/index.html#timeline), [open all eight studies](/home/user/data/research/2027-01-01-continuous/index.html)
or [try story 10](/home/user/data/research/2027-01-01-continuous/pickup.html#10/hint/final/0/0/hint).
The offline viewer shows the recorded decisions. It needs no model.

### Try your own interruptions

Run `./memory --demo --console` and enter these lines one at a time.
The notebook starts with the same six observations. The CPU commands
work without model weights.

```text
history Lily city
fact Lily city Paris
resume "The fishing boat was on the lake." --label reading --include Lily city --question "Where is Lily now?"
lookup Lily city --at 5
status
exit
```

The new message includes Paris. The earlier lookup still gives Boston.
This playground vanishes on exit. For a persistent notebook, run
`./memory FILE init` once, then `./memory FILE console`. Changes
commit as you enter them. Add `--read-only` to the console command to
inspect an existing file without recording changes. Use `help`,
`help resume` or paste a JSON request from the story viewer. Quote
multiword text. No shell commands are evaluated. The model, if used,
stays loaded for the session. Each request supplies its own fragment.

### Come back after an interruption

`timeline` shows both passages and facts, in the order they happened.
It returns the last eight by default. Use `-k` for 1–32 observations
and `--at` to go back. The JSON field `next_at` is the cutoff for
the preceding page. Summaries, requests and drafts never enter this
list. Here is an example for a fresh `./memory --demo --console`.

```text
timeline
fact Lily city Oslo --if-at 6
timeline -k 2
fact Lily city Oslo --if-at 6
timeline --at 6 -k 2
exit
```

The first update becomes #7. Repeating the same command is refused.
The old page ends with #6, Chicago. If the process stops before
acknowledging a write, reopen the same local file in a writable
console. Check the timeline. Retry with the **same** `--if-at`
number to avoid appending twice. If the number has changed, inspect
what was actually saved before submitting anything new.

`--if-at N` is optional on `add` and `fact`. It compares the last
observation number inside the write transaction. Use 0 before the first
observation. It cannot tell who wrote a new record or detect a switch
to another file. With no guard, repeated writes are separate events.

## Give one context to a reasoning model

[Future test of cached attention on opened branches](#warming-up-the-tree-during-reasoning)

The fragment and the question play different roles. The first is what
you have already seen when you return. It selects a passage. Only then
does the notebook add the question and any requested current facts.
One local process can keep the reader loaded. No chat messages, guesses,
drafts or retrieved passages become new observations on their own.

Here is a standalone CPU example for a work project.

```bash
work=$(mktemp -d)
day="$work/project.db"
./memory "$day" init
./memory "$day" add --label launch 'Iris drafted the scale drawing. Check the beam length before ordering.'
./memory "$day" fact Iris office Boston
./memory "$day" add --label travel 'Collect the tickets before boarding.'
./memory "$day" fact Iris office Chicago
./memory "$day" resume 'Finalizing the beam length.' --label launch --mode book \
    --include Iris office --question 'What should I check, and which office should I contact?'
./memory "$day" --json resume 'Finalizing the beam length.' --label launch --mode book \
    --include Iris office --question 'Where is the drafter based?' --at 3
./memory "$day" lookup Iris office
./memory "$day" open 2
```

Use `result["context"]["message"]` when `result["context"]["status"]`
is `ready`. This is a single user message with a small JSON evidence
block, the fragment and the question. It contains one passage or
note, its observation number, the cutoff and up to four fact versions
including any followed field. If status is `clarify`, use the
`request` field. There is no prepared message. In either case
inspect the retrieved evidence. The outer search trace does not belong
in the prompt.

* A fact has an exact, case-sensitive subject and field. Each call to
  `fact` appends a version, including repeated values. All fact and
  passage numbers share one clock. `lookup` returns the most recent
  version at the requested time. `recent` and text search cover only
  passages. Fact writes do not affect word counts or the note backlog.
  Existing passage-only notebooks need no migration.
* `--include SUBJECT FIELD` asks for a known key. Repeat to add
  other facts. `--names Lily Lucy --follow city` asks the model to
  resolve the key from a selected passage first. With `--question`
  the notebook asks for clarification if both names are present,
  the two orders disagree, a name lacks evidence or a fact is missing.
  Without a question, the raw two-choice lookup follows the measured
  protocol and may accept a passage mentioning both. Check the warning.
  A plausible name in a different passage can still mislead either path.
* `--mode book --label NAME` looks through the latest 256 passages in
  a **known** collection. Unlike the 32-passage label filter it keeps
  zero-overlap candidates, using recency to break ties. This lets the
  model check a continuation even when none of its words match.
  A purely lexical question with no shared terms or an exact tie
  for first place asks for another clue, even with `-k 1`. For
  example, if two entries match “compass” equally, try “compass
  in the boathouse”. Browsing without a question still prefers the
  more recent entry. Older passages outside the cap may be available at
  an earlier cutoff. Unknown labels do not trigger a global fallback.
* `--rank note --reopen 4` scores notes against the returning words,
  rescores the best four using the stored originals, and reads one
  passage. Original score ties keep the earlier lexical order.
  The model score gap is the second-best loss minus the winning loss,
  in nats per token, on that final list. It measures relative fit
  among the candidates that were examined. It cannot tell you if the
  original even reached the list. With `--min-gap X` a smaller gap
  or a missing second score stops before any name or fact lookup.
  There is no calibrated default. With `--question`, an exact model
  tie also prompts for a longer fragment.
* `--question '…' --draft` optionally invokes the same frozen model.
  Local drafts allow 4,096 input tokens and 96 generated tokens. The
  message builder allows 32,768 UTF-8 bytes. An oversized message
  requests a shorter input. Drafts, including citations they generate,
  are unverified. Printed evidence numbers come from the database.
  The command flags missing or unexpected references of the form
  `[#2]`. Matching references do not establish that the claim is true.
  In the demo the reader correctly found Lily and Boston, then invented
  a departure from Boston. The observation says only that she visited.
  Only use trusted input. Storing text as JSON cannot prevent a model
  from following instructions in it.

### Reuse a process

`stream` reads one JSON list of command arguments per line. It emits
one JSON result or error per line and loads the reader lazily. Inputs
are handled in order. Every line is a new request with no hidden
conversation. Pass more of the return explicitly as it arrives.
A fact or passage can arrive between requests. Reads stay at their
selected cutoff. The model remains frozen. Use the database created
above for this CPU example.

```bash
./memory "$day" stream <<'STREAM'
["resume","beam","--mode","book","--label","launch"]
["fact","Iris","office","Denver"]
["resume","beam length","--label","launch","--include","Iris","office","--question","Where is the drafter based now?"]
["lookup","Iris","office","--at","4"]
STREAM
```

For an existing notebook, copy the SQLite file from the data directory
to local disk before using it. The small pilot contains 2,048 passages
plus 32 visits. The full notebook contains 65,536 passages and 32 visits.
Both contain the original calendar and a single spelling per story. They
exclude questions, probe answers and alternate histories. Choose a label
and fragment in the [viewer](/home/user/data/research/2027-01-01-continuous/pickup.html)
and expand the command at the bottom of the page. Use the **run** file
with the viewer. The full file is about 902 MiB. Each story has an artificial label.
To end a stream, send end of input with Ctrl-D on Linux.

```bash
folder="$HOME/data/research/llm-fundamentals/exp_00610/001_pickup"
work=$(mktemp -d)
cp "$folder/run/notebook.db" "$work/notebook.db"
./memory "$work/notebook.db" open 5516 --note
./memory "$work/notebook.db" lookup Ben city --at 16400
./memory "$work/notebook.db" lookup Ben city
./memory "$work/notebook.db" stream
```

### Find an activity or trace a change

If the book name has slipped your mind, browse the labels in the last
256 **passages** at a time. Each row shows the last matching observation,
label and number of passages in this window. Empty quotes mean no label
was supplied. Use the printed `--at` value to walk back a window.
Only you choose a label to supply to the reader.

```bash
./memory "$work/notebook.db" activities
./memory "$work/notebook.db" activities --at 16400
./memory "$work/notebook.db" history Ben city
./memory "$work/notebook.db" history Ben city --at 16400
./memory "$work/notebook.db" status
./memory "$work/notebook.db" verify
```

`history` shows every recorded version of an exact subject and field,
including duplicate observations. It returns up to eight per page, or
use `-k` to request 1–32. Both commands return `next_at` in JSON for
the next page. They work in a stream, too. Neither command adds its
results to the context automatically.

Run `verify` separately on local disk during downtime. It scans the
whole notebook to check structure, including note references and
observation order. It cannot establish whether a generated summary
is accurate, whether a record was never added, or whether a backup is
complete. Keep your source observations and backups separately.

### Keep a restart point

The exact generated notes matter. The same model can write different
text if you regenerate in different batch sizes. A writer version
identifies a recipe. A snapshot preserves the actual records, both
note views and any pending backlog. Make one before experimenting
with a different writer, or before changing a working notebook.

```bash
./memory "$work/notebook.db" snapshot "$work/reading-saved.db"
./memory "$work/reading-saved.db" status
./memory "$work/reading-saved.db" verify
```

A snapshot is a separate SQLite file. You can read it immediately.
To keep it unchanged, make another copy before appending new
observations. Work on a local filesystem that supports hard links,
allow enough room for the full database and choose a fresh filename.
The command checks the copy and prints its SHA256. The digest belongs
to the copy because SQLite can change header bytes during backup.
Close writers before moving either file. Neither the model weights
nor a conversation are included.

## Search a notebook locally

From the repository root, run the following in one shell. The notebook
uses Python and SQLite. It works offline on a CPU. Each command reopens
the same local file. Use a fresh directory to try the example.

```bash
work=$(mktemp -d)
book=$work/day.db
./memory "$book" init
./memory "$book" add --label reading 'Iris found a brass compass in the boathouse.'
./memory "$book" add --label work 'Reserve the meeting room for the design review.'
./memory "$book" add --label shopping 'Ask for a replacement compass.'
./memory "$book" search 'Who found the compass in the boathouse?'
./memory "$book" search 'compass' --at 2
./memory "$book" --json search 'compass' --label reading
./memory "$book" open 1
./memory "$book" recent -k 2
```

A search shows earlier passages and evidence numbers. You can inspect
a numbered source or change `--at` to see exactly what was available
before a later observation. A label is an optional hint you provide.
The example uses three labels, with one shared chronology. When using
a label, search covers the 32 most recent matching notes at the cutoff.
For multiline input, pipe text to `./memory "$book" add -`.
Each observation may contain up to 8,192 characters.

The prototype indexes English words and simple plurals. Names are
searchable by default. Use `init --ignore Lily Lucy` to exclude specific
names from word search and mask them for model ranking. The study suppresses the 16 possible
names in its index to rule out a shortcut. An unlabeled query considers
up to 96 distinct terms. The current default reads the newest 16
matches for each of 12 rare terms. A frequent word can crowd out an
old note. Check the retrieved passage before relying on it.

This is a local, unencrypted database. Store it on local disk. Keep the
originals. It has no automatic redaction, access control or tamper
protection. Use trusted text and close writers before copying the file.
The older handover example below uses a separate JSONL format.

## Let older passages compete

The same notebook can look beyond the latest matches. Enable the extra
index on an existing database or start one with `init --pairs`.
Here `$book` refers to the example above.

```bash
./memory "$book" index
./memory "$book" --json resume 'The brass compass was missing from the boathouse.'
./memory "$book" resume 'The brass compass was missing.' --mode spaced
```

`search` always uses the original word lookup. `resume` returns one
passage. It defaults to combined word-pair and age sampling when the
extra index exists. `--mode spaced` uses sampled single words. The
pair directory adds a substantial storage cost. `--label` uses a
separate search over the last 32 records with that label. Only use
a label you actually know. Use `--mode book` with `resume` for the
256-passage option. New observations extend an enabled index
in the same transaction. Each search can use `--at N`.

### How work grows with the archive

For a fixed number of writer versions and bounded text, subject and
cue lengths, the online notebook uses B-tree seeks. The global pair
path checks at most 96 term frequencies and 66 pair frequencies, then
samples up to 192 postings. The book path reads at most 256 passages.
Either path can miss an old source. The optional pair directory adds
up to 276 rows per passage from the last 24 distinct indexed terms.
Typed facts use an indexed predecessor query at the supplied time.

With those caps and a bounded number of requests per observation,
indexing and querying N observations takes O(N log N) database work
and O(N) stored records. This says nothing about a speedup on a
specific machine. Each model call still uses dense attention inside
a bounded prompt. A full snapshot, initial pair-directory build
and structural audit are separate maintenance operations. Repeating
a full scan at every turn would lose the bound.

### Optional frozen reader

The notebook can write notes locally with the same frozen weights as
the study. Use the Python environment under `llm-fundamentals/dev/venv`
and GPU 0. If needed, `make -C llm-fundamentals/00609-memory-note-rank fetch`
downloads and verifies the weights. No notebook content is uploaded.
The following commands create a fresh local example.

```bash
work=$(mktemp -d)
book=$work/demo.db
./memory "$book" init --pairs
./memory "$book" add --label reading 'Lily and her father set off in their little fishing boat. They wanted to try their luck on the lake before sunrise.'
./memory "$book" add --label errands 'Bring home lemons from the market for tea.'
./memory "$book" add --label reading 'Lucy caught a yellow butterfly in a net. She opened her hands and watched it fly past the pond.'
./memory "$book" summarize
./memory "$book" open 1 --note
cue='The boat rocked gently on the lake as the fishing line began to move.'
./memory "$book" resume "$cue" --rank note --read note --names Lily Lucy
./memory "$book" resume "$cue" --rank source --read source --names Lily Lucy
```

* `summarize` backfills missing notes in batches. It leaves existing
  notes unchanged. A note records a source digest and writer version.
  To inspect another version pass `--writer` with its exact ID. The
  cutoff refers to source observation time. Summarizing an old entry
  today also makes the note available in earlier views of that entry.
* `--rank` chooses how to sort the shortlist of up to 16 passages
  (change with `-k`, up to 32). Use `lexical` for words only. Model
  ranking uses a short note or full passage to estimate how likely the
  **observed fragment** is. A fragment is different from a question
  about it. The model processes one candidate per independent prompt.
* `--read` chooses what you see and what goes into the answer prompt.
  `--names` is optional. Only this final step sees those two options.
  The two answer orders must agree, and the selected name must appear
  in both the reading view and the original. For a question, conflicting
  or missing names stop the call before the model chooses. For a raw
  probe the check happens after the model answers. Neither check
  establishes that the passage itself was the right one. A wrong memory can contain a plausible name.
* CPU search and source checks still access text. Saved notes do not
  replace the original. Personal notes keep names in search by default. The F609
  study deliberately masks its 16 names for ranking and uses saved
  token IDs. The CLI re-encodes the note text, so use the study scripts
  for exact reproduction. Each command loads the model only when
  needed. Use shorter inputs if a neural prompt exceeds its token
  budget. Summarization allows 12,288 input tokens per batch, ranking
  4,608 and answering 6,144.

### Make notes when time is available

You can record text immediately and delay the model work. In the
example above, `$book` already has notes. Append more events in the
same process and use spare turns to catch up.

```bash
./memory "$book" stream <<'STREAM'
["add","They tied the fishing boat to the western dock.","--label","reading"]
["fact","Lily","city","Chicago"]
["status"]
["resume","The fishing boat drifted beside the western dock.","--rank","note","--reopen","4","--pending","source"]
["summarize","--limit","1"]
["status"]
STREAM
```

* `status` reports the visible passage and fact counts. For each writer
  with at least one completed note you get a number ready, the last
  passage's observation number and the remaining work. Before the
  first note, all passages are pending. `status --at N` restricts the
  report to passages already visible at N.
* `summarize --limit 32` takes up to 32 pending passages, oldest first.
  The limit applies to passages, not tokens or seconds. Each command
  runs to completion before the next line. Keep one summary writer. A restart
  uses completed batches. Reissuing a command after an interruption
  may add another batch if earlier work already committed.
* With missing notes, `--rank note` normally reports an error. Add
  `--pending source` with the default source view to rank the entire
  shortlist using original text instead. This can cost more. The
  response says `fallback: pending-notes` in JSON and identifies its
  actual ranker. No passage is dropped to favor an older summary.
  This option cannot be combined with an explicit writer or a note
  readout. After catch-up the same request may rank differently.

### Keep recording while the GPU works

For this arrangement use **one local database, one process adding
observations and one process writing summaries**. Keep your CPU console
open. In another terminal point the command at the same file. For
example, for an existing local notebook called `reading.db`, run this in the first terminal.

```bash
./memory reading.db console
```

Append entries with `add` and `fact`. Use `status` to see how many
passages are waiting. In the second terminal request a bounded amount
of summary work when the GPU is available.

```bash
./memory reading.db summarize --whole-batches --limit 256
```

While it runs, the console can keep adding text, recording facts,
looking up earlier versions and searching on the CPU. New
observations appear immediately after their transaction commits.
The summarizer takes the cutoff once at the start. Later arrivals
wait for another call. Use a second `console` instead of a separate
command for each turn if you want to keep the model loaded. Use
only that second process for anything that needs the GPU. A command
still blocks its own process. There is no automatic scheduler.

SQLite still serializes commits. The notebook generates outside
the transaction and tries to acquire the write slot between appends.
A sustained lock can still time out. If this happens, check `status`
and the latest records before continuing. Start another backfill
for remaining work. Repeating an `add` or `fact` deliberately creates
another observation. Stop both writers before moving the file.
Use a fresh local database or a local working copy, never the
shared archive. See the [concurrency check](llm-fundamentals/00610-memory-pickup/LIVE.md).

### Reproduce a writing schedule

If you expect to regenerate summaries from the original stream,
use `summarize --whole-batches` consistently on a fresh notebook.
This fixes the grouping to passages 1–32, then 33–64 and so on.
Fact updates do not take up any of the 32 places. For example, with
55 pending passages `summarize --whole-batches --limit 45` writes 32
and leaves 23 waiting. A limit below 32 writes nothing. The response
names the batch size and the outstanding work.

Keep using the same option on later calls. Ordinary `summarize` can
finish a partial group, which changes the batching and may prevent
a subsequent grouped append. The command refuses to extend a partial
group in this mode. It cannot detect previous changes to groups that
already ended at a multiple of 32. No note is replaced. While waiting
for a full group, use `--pending source` or ordinary text search.
Choose snapshots for exact preservation, including after a change
to the software or device.

## Try a transfer on the CPU

This separate handover example requires the repository checkout.
The portable bundle includes the notebook and the recorded handover
viewer.
From the repository root, run the complete example or use a fresh
journal. The grammar in this example is deliberately small.

```bash
cd llm-fundamentals/dev
python3 handover_cli.py --demo
work=$(mktemp -d)
python3 handover_cli.py --journal "$work/notes.jsonl" <<'STREAM'
desk library
1 Alice gave the green box to Bob.
Alice is in Paris.
desk workshop
1 Bob received the green box from Jane.
desk library
2 Charlie took the green box from Bob.
Alice is in London.
The green box has contained the diamond throughout.
STREAM
python3 handover_cli.py --read-only --journal "$work/notes.jsonl" <<'STREAM'
desk library
? diamond initial
? diamond middle
? diamond current
? diamond city
STREAM
```

The second process can answer without any model. It reads the green
box, then the first handover and finally Alice's updated location.
The answers are Alice, Bob, Charlie and London. Add an observation
number after a question to query the journal as of that point. Only
observations already in the journal can be requested. Use `--json`
to see keys, witnesses and node counts. Questions never become facts.
Select the desk again when reopening. A desk is an explicit activity
key within one archive. There is no separate language model per desk.

Run `make fetch` in [the experiment directory](llm-fundamentals/00603-memory-transfer-history/)
to download and verify the pinned model if needed. For neural writes
use `venv/bin/python handover_cli.py --model /tmp/frozen590/Qwen2.5-3B-Instruct`
from `llm-fundamentals/dev` with a fresh journal. Only the two names
are inferred. Other fields, the question plan and the interpretation
of missing evidence are provided by the program. Omit `--model` for
a literal parser. Each record identifies its own writer. The benchmark
uses batches of independent prompts. Single calls may differ on close logits.

## How the journal works

* [Journal](llm-fundamentals/dev/continuous.py) appends the source, key,
  writer and small value together. A location update supersedes the
  previous version. Two reports about the same event should agree.
  A disagreement preserves two witnesses for inspection. A duplicate
  cannot silently resolve it. Round one and round two have different keys.
* [Queries](llm-fundamentals/dev/handover_stream.py) resolve two or three
  links. A missing link returns the failed address. The middle owner
  must agree on both sides of the handoff. Here “current” means after
  the required second transfer. If that event is absent we ask for it.
* The [AVL index](llm-fundamentals/dev/memory_avl.py) searches by key
  and observation time. With bounded keys and payloads, reads and writes
  take O(log N) work each and storage is O(N). Restart rebuilds the
  tree in O(N log N). The text model still uses dense attention on
  individual prompts. Replaying all history per question would discard
  this advantage.
* Use one local file and a single writer. The prototype keeps the whole
  journal in RAM, flushes records and syncs on clean CLI exit. Truncated
  records or broken timestamp sequences raise an error. Back up the
  original before any manual recovery. There is no concurrent server,
  encryption, tamper detection or automatic recovery of lost suffixes.

## [F603](llm-fundamentals/00603-memory-transfer-history/README.md) · Return after two handovers

Ordered records gave 2,044/2,048 correct answers with the right evidence. Direct English gave 704. A grammar rule gave 2,048. Swap the original owners while keeping the ending fixed. Follow the predicted name to the updated visit and verify every stamp. The activity, event schema and question program were supplied.

### Let the frozen reader choose

From the [F604 directory](llm-fundamentals/00604-memory-reader-choices/),
`make ask` runs the four first-day questions on a saved journal.
The following command from `llm-fundamentals/dev` changes the item or
question without rebuilding the archive.

```bash
journal=~/data/research/llm-fundamentals/exp_00603/001_history/run/journal.jsonl
venv/bin/python memory_ask.py "$journal" --desk day-1 --item coin --at 12 --json \
    "In what city is the original owner of the coin now?"
```

Omit the final question to read one per line on standard input.
The model can finish too early. Inspect the retrieved sources before
trusting its answer. The answer prompt sees only short summaries.
The original text in the JSON is included afterwards for inspection.
These prompts and the demos use one-token names and cities.

## [F604](llm-fundamentals/00604-memory-reader-choices/README.md) · Which record should I open?

Qwen chose sufficient evidence and answered correctly on 193/2,048 valid questions. Supplied records gave 1,214 correct answers and the F603 script gave 2,044. Measure stopping and interpretation separately. Qwen finished on the box color alone on 1,390 valid questions. The supplied evidence produced only 22/512 correct intermediate owners. Unknown was always right with no memory on adverse questions.

## [F605](llm-fundamentals/00605-memory-role-display/README.md) · Label the two sides of a handover

With supplied evidence, labels improved 1,214 to 1,678 of 2,048 valid answers. Reversing the lines gave 1,862. Reverse the lines without changing the facts. Only 108/512 intermediate owners were right in both orders. Even a broken chain gave the original intermediate name 417 times. The city address was supplied.

## [F606](llm-fundamentals/00606-memory-question-program/README.md) · Translate a question into two choices

Four examples improved reliable interpretation from 206 to 339 of 768 questions. A keyword rule got 544. Give the executor the intended request as a control. It answered 24,528 of 24,576 valid cases with the right evidence. Every question about a location included the word “city”. Only 14 of 48 wordings worked across all items with examples.

Run `make ask` in the [F606 directory](llm-fundamentals/00606-memory-question-program/) to try questions with the activity and item fixed. If two readings disagree, the program asks for clarification. [Read the six example questions](llm-fundamentals/00606-memory-question-program/questions.txt).

## [F607](llm-fundamentals/00607-memory-concrete-queries/README.md) · Ask about a miniature example first

On new phrasings, fictional examples gave 421/768 correct requests versus 289 for abstract choices. A keyword rule got 368. Require agreement after changing both identities and record order, then count accepted mistakes. Four readings still agreed on 101 wrong requests. The gain over the rule was uncertain.

[Explore the requests and evidence](/home/user/data/research/2027-01-01-continuous/questions.html). Select a question, change the story or reverse the line order. Inspect where the decoded program goes in the actual journal. This page runs offline.

## [F608](llm-fundamentals/00608-memory-reading/README.md) · Returning to an interrupted story

The reader recovered 192/192 stories with the right passage. Searching 16,384 passages gave six. A supplied group of three narrowed search enough to recover 172. Separate failure to reach a source from ranking and reading. In 126 cases a selected word matched, but newer postings crowded out the source. Supplying all three passages at once gave 72. Counting names gave 192 because each distractor contained a different option.

[Try the interrupted story](/home/user/data/research/2027-01-01-continuous/reading.html). Open story 39 and step through the three archive sizes to see an old passage fall off the newest-16 list.

## [F609](llm-fundamentals/00609-memory-note-rank/README.md) · Choose a memory by predicting the return

Ranking and answering from short notes solved 63/192 returns versus six using the original search and 42 with improved word search. Ranking full passages solved 94. When 95 true sources reached the shortlist, predicting from original text selected 94. The top four notes included 91. Supplied notes retained 166/192 wins, below the 90% target. Exact name counts matched the reader. The pair directory added only one net shortlist hit over spaced words.

[Inspect a real note, the source and how they predict the return](/home/user/data/research/2027-01-01-continuous/notes.html). The explorer includes successful and failed name edits.

## [F610](llm-fundamentals/00610-memory-pickup/README.md) · Pick up an activity and follow a changing fact

With a supplied book, the reader recovered the story, person and updated city on 339/384 paired returns. Global search solved 115. Reopening four originals kept 339/345 of the full-list wins at 60.69% of ranking inputs. With the same per-question ceiling, reading in lexical order solved 327. The hint and candidate search both changed. The live command got 336/384 on stored history. Counting names matched the model. Writing and ranking with notes cost 10.11 times as many tokens as ranking originals over 384 queries.


[Explore the full series](/home/user/data/research/2027-01-01-continuous/index.html).
The CLI recovered the exact source and latest visit in 336 of 384
final returns. Sixteen other accepted answers came from a different
story. These cases used one stored history. The intervention study
above also changed the name and the schedule. All 45 final failures
with the book were in the lowest quarter of the final score gaps.
The three further live misses each moved the true note from fourth
to fifth. These observations suggest two different places to check
uncertainty. Neither gives a threshold that has been validated on new
stories.

Changing the generation batches changed one or both notes on
5,595 of 16,640 passages. After a restart, fixed chronological groups
of 32 reproduced both views exactly on this device. A snapshot also
preserves pending work. In the smaller 2,048-passage check a foreground
process recorded new events while the GPU summarized older ones.
The original lock failure and the successful retry are documented
in the [deployment checks](llm-fundamentals/00610-memory-pickup/README.md#accepting-observations-while-the-gpu-works).

## [F611](llm-fundamentals/00611-associative-memory/README.md) · Test all the links

Run the [open suite](MEMORY_EVAL.md) or [compare the evidence delivered to the same reader](/home/user/data/research/llm-fundamentals/exp_00611/001_reference/index.html). On MuSiQue the candidate pool contained the complete chain for 1,580 questions. Only 307 kept the complete chain in the first four. On the isolated NoLiMa panel the index had no term connecting the question to its target. Ranking alone cannot fix a missing candidate.

## [F612](llm-fundamentals/00612-e5-retrieval/README.md) · Dense passage retrieval

Flat E5 recovered full evidence on 633/2,417 MuSiQue questions against 307 for the notebook. It gained 440 and lost 114. During an exact binding check the word index kept all 24 and E5 kept 20. Keep both as references. Use the [frozen vector recipe](MEMORY_EVAL.md#use-the-frozen-e5-reference) before varying which passages the search can see.

## [F613](llm-fundamentals/00613-e5-tree/README.md) · Follow a cue through the summaries

The E5 similarity tree kept 345/392 flat LongMemEval wins at 38.8% of comparisons. Pruning removed a required source on 43 of the 47 lost wins. Time grouping kept 332. In Group, 45 of the 47 lost queries returned four records. Triggering extra work only when a result list is short misses those cases. Use the [comparison page](/home/user/data/research/llm-fundamentals/exp_00613/001_tree/index.html) to separate sources lost during pruning from failures at ranking. Test ten branches against eight on the same Group tree. Count retained multi-source wins, all comparisons, rebuild cost and latency.

## [F614](llm-fundamentals/00614-e5-pairs/README.md) · Measure the cost of each summary level

One layer of E5 pairs kept 354/392 flat LongMemEval wins in time order and 365 in similarity order, up from 332 and 345 with deep routing. The top eight similarity pairs contained at least one window of every required source on 380 of those 392. The ranker retained 365. Separate source access from final selection. [Inspect coverage](/home/user/data/research/llm-fundamentals/exp_00614/001_pairs/index.html). Four 480-token windows exceed the encoder limit. The next comparison remeasured pairs after shortening the windows.

## [F615](llm-fundamentals/00615-e5-short/README.md) · Shrink the windows first

Shortening E5 windows from 480 to 120 tokens raised complete LongMemEval retrieval from 365 to 382/470 with time pairs and from 374 to 392 with similarity pairs. The scan also improved, from 392 to 407. [Explore the matched results](/home/user/data/research/llm-fundamentals/exp_00615/001_short/index.html).

## [F616](llm-fundamentals/00616-e5-direct/README.md) · Read the original text for the next summary

Direct E5 summaries of four windows kept 368/382 chronological and 377/392 similarity pair successes on LongMemEval with 42.3% fewer comparisons. Time went from 382 to 381 complete returns and similarity from 392 to 390. Each gained 13 new successes. The similarity result was 390/470 with 150,112 comparisons. The original 480-token scan got 392 with 133,692. The top scan is still linear. [Inspect losses by stage](/home/user/data/research/llm-fundamentals/exp_00616/001_direct/index.html).

## [F617](llm-fundamentals/00617-e5-parents/README.md) · Combine two summaries without reading the original text

With similarity grouping, LongMemEval complete retrieval was 391/470 for the normalized mean, 390 for direct E5 and 388 for the learned parent. Averaging kept 384/392 complete two-level returns. The Transformer learned to approximate E5 more closely on separate TinyStories inputs. That did not translate into a reliable retrieval gain. [Compare the methods](/home/user/data/research/llm-fundamentals/exp_00617/001_parents/index.html).

## [F618](llm-fundamentals/00618-e5-octets/README.md) · Does another level pay for itself?

Four levels found all LongMemEval evidence on 388/470 with 119,168 comparisons. Three levels got 391 with 150,117 and the original scan 392 with 133,692. Opening 32 groups of eight kept at least one window from every required session on all 470 supported questions. Six of the eight losses against three levels had already lost a previous best window there. The fourth level missed the target by two. All eight losses against three levels needed several sessions. Median cached lookup took .444 ms against .246 for the original scan. [Inspect the comparison](/home/user/data/research/llm-fundamentals/exp_00618/001_octets/index.html).

**Proposal** · Test opening 44 groups of eight instead of 32, keeping 16 groups of four and eight pairs. Aim for 390/470 below 133,692 comparisons. Count both gains and losses. On these histories the bound is 131,185 comparisons. Fixed-depth search still scans all top summaries.

## [F619](llm-fundamentals/00619-e5-routing/README.md) · What transfers when we train summaries for retrieval?

On LongMemEval, averaging found all evidence on 388/470, learned weighting on 384, a Transformer on 379 and two learned vectors on 363 against 361 for two fixed vectors. All fit the work budget. No method met 390. [Suite](/home/user/data/research/llm-fundamentals/exp_00619/001_routing/index.html) · [Training and depth](/home/user/data/research/llm-fundamentals/exp_00619/001_routing/training.html).

**Depth** · Train a shared merge on two levels of [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/), then apply it again. With space for 16 original windows the single-vector Transformer kept the desired passage on 548 more of 8,439 held-out questions at the second merge and 230 fewer at the third. Full search gained 40 with an interval spanning zero.

**Incomplete groups** · Across 64 LongMemEval histories a leftover raw passage outranked every top summary in both Transformers. Only one reached the top 16 on the original vectors. Training always compared full groups within a level. It could change the common score offset without affecting the loss. A and C still had the same 46 successes here. Check absolute scores as well as ranking at each merge.

**Follow-up** · [F621](llm-fundamentals/00621-e5-repair/README.md) tested the exact mean first selection with frozen learned summaries below. Variable archive lengths during training remain open.

## [F620](llm-fundamentals/00620-e5-geometry/README.md) · What changed in the vectors?

F619’s single-vector Transformer retained higher effective rank than averaging within all 500 LongMemEval histories at merge three. Its top choice agreed with averaging on 42.4% of queries over complete groups. Matching cosine rose from .108 to .913 after centering. A common shift changes competition with raw passages but cannot explain new winners among fully merged groups. Both learned Transformers retained substantial variation and both showed drift. Compare geometry at fixed sample counts and use the actual incomplete groups to check raw versus learned scores. [Inspect both panels](/home/user/data/research/llm-fundamentals/exp_00620/001_geometry/index.html).

**Follow-up** · [F621](llm-fundamentals/00621-e5-repair/README.md) compared the hybrid, moment alignment and competition between depths. An offset shared by every complete node in a query leaves their ordering unchanged.

## [F621](llm-fundamentals/00621-e5-repair/README.md) · When does better scoring help retrieval?

On LongMemEval, averaging kept all evidence on 388/470, the original Transformer on 379, the hybrid on 383, alignment on 377 and mixed-depth training on 380. All three changes improved held-out SQuAD retrieval but missed 390 on conversation memory. Mixed training cut lone-window wins from 64 to 2 of 64. Every method still got 46/58 on the supported subset. [Compare methods](/home/user/data/research/llm-fundamentals/exp_00621/001_repairs/index.html).

Averaging over original leaves selected the hybrid’s top branches. The two lower decisions used F619’s frozen Transformer. Alignment gained 202 and the hybrid gained 185 of 8,439 held-out SQuAD questions over averaging. In conversations, retrieving a weaker passage can preserve a session but reduce its final rank. Seven of ten hybrid losses against averaging dropped at least one of the baseline’s best supporting passages when choosing pairs. The ranking and score diagnostics each capture only part of the end result.

**Follow-up** · [F622](llm-fundamentals/00622-e5-middle/README.md) held both earlier selections fixed and replaced the pair scores.

## [F622](llm-fundamentals/00622-e5-middle/README.md) · Isolate the pair decision

Learned scores only in the middle recovered 387/470 LongMemEval questions against 388 for averaging and 383 for the hybrid. Mean pair scores recovered six of seven targeted misses but kept only two of the hybrid’s five gains. Both conversation intervals include zero. The new search changed just two outcomes among the 455 questions where the earlier controls agreed. On held-out SQuAD, middle-only scoring got 7,821/8,439 against 7,703 for averaging and 7,888 for the hybrid. [Inspect individual cases](/home/user/data/research/llm-fundamentals/exp_00622/001_middle/index.html).

H and P both use learned pairs to build quartet vectors. P uses separate mean vectors when choosing pairs. The gain against H on conversations remained uncertain, while H had a clear advantage on articles. Keep the full original evidence available.

**Follow-up** · [F623](llm-fundamentals/00623-e5-budget/README.md) tests both search widths.

## [F623](llm-fundamentals/00623-e5-budget/README.md) · Where to spend the next comparisons

Opening 16 pairs reached 392/470 on LongMemEval. Opening 40 groups of eight reached 388 at the same 127,168 comparisons. The wider last selection gained 11 and lost seven against 388 for the narrower tree. Its paired interval includes zero. It retained 374 of the long scan’s 392 successes. [Inspect the requests](/home/user/data/research/llm-fundamentals/exp_00623/001_budget/index.html).

Late restored all sources to the candidate pool for 27 of 46 previous pair misses. Eight reached the final four. Seven formerly correct cases were displaced at ranking. Both new widths retain a linear top scan. Test a growing tree with immutable branches at 1,024 through 131,072 windows. Compare bounded similarity pairing against chronological pairing and exact search.

## [F624](llm-fundamentals/00624-e5-growth/README.md) · Logarithmic lookup with older and newer targets

At 131,072 windows both online trees used 1,010 comparisons. Time retained 267/580 exact old hits and Near retained 199. Both missed 90% retention. The first block favored Time. On newer targets Near retained 28/146 and Time seven. Each doubling added 94 comparisons. Old versions replayed exactly. [Explore the growth curves](/home/user/data/research/llm-fundamentals/exp_00624/002_disjoint/index.html).

An adjacent rotation left 149/192 assignments in the same article and hit 69 times. The corrected disjoint rotation hit twice. The 199 old flat hits lost on both paths need a different search. Near lost 244 at heights eight and nine, where each cut covers 256 or 512 originals. Test a single wider path against two paths at equal cost.

## [F625](llm-fundamentals/00625-e5-latent/README.md) · Predict an absent paragraph

Masked prediction retrieved 7,948/8,439 article targets at the end of search but recovered 383/470 conversations against 388 for averaging. At the unseen merge it got 5,058 against 5,074 with a displaced target from the same article. It missed the primary test. Visible reconstruction reached 3,670 there. [Inspect depth, geometry and the final ranking](/home/user/data/research/llm-fundamentals/exp_00625/001_latent/index.html).

J beat the displaced control at final retrieval by 35. The live lead appeared after the middle choice. The two paths differed upstream. Keep this a secondary result and check it on fresh articles. The conversation baseline stays unchanged.

## [F626](llm-fundamentals/00626-e5-links/README.md) · Read a first result as a second cue

A title mentioned only in the first result raised complete MuSiQue evidence from 633 to 835 of 2,417. It fixed 209 and broke seven. Only 9/405 four-step questions had all evidence. The method saw every title in a supplied pool. Question-only promotion reached 647 and shifted promotion 626. [Explore the seven losses and 209 gains](/home/user/data/research/llm-fundamentals/exp_00626/001_links/index.html).

197 repairs used a new paragraph linked in the annotated forward direction. No decomposition reaches selection. Across all histories, any support fell by one. The benefit comes from completing chains after a good start.

## [F627](llm-fundamentals/00627-e5-reader/README.md) · Use a known template to recover an ordered relation

One E5 event transcribed into eight Qwen positions gave 1,014/1,024 ownership answers and 118/128 complete panels. Text gave 1,015 and 119. The direct city pilot failed even on text with 382/512 and zero complete panels. Main city testing stopped. Reversing the recalled actors cut accuracy to 10/1,024. Nearest training tokens recovered every slot, but the record costs 3,072 bytes against 32 for IDs.

Nearest lexical choices recovered every held-out event. The adapter was trained to reconstruct five embedding positions. It does not establish that Qwen could use an opaque memory or learn an unsupervised vocabulary.

## [F628](llm-fundamentals/00628-e5-bridge/README.md) · A correct intermediate answer can be ignored

With a correct generated owner, asking about “that person” still got only 298/512 city answers. Qwen chose the first listed city 390 times. Zero of 16 complete panels on text blocked the recalled-vector test. Exchanging the generated name cost only 66 answers. No main city requests were used. [Inspect the pilot](/home/user/data/research/llm-fundamentals/exp_00628/001_bridge/).

Only 93 of 256 display swaps kept the same output. The pilot used actual predictions as the earlier answer. Retain this as a negative control for literal query reuse.

## [F629](llm-fundamentals/00629-e5-explicit/README.md) · Reuse a generated cue directly

Explicitly repeating a generated owner gave 3,938/4,096 correct owner and city chains from E5, versus 3,942 from text. A program supplies the address and rewrites the question. The reader missed 118 cities even after a correct recalled name. The text pilot rose from 298 to 487 of 512. Exchanging the generated name reduced city accuracy to 25. [Explore the questions](/home/user/data/research/llm-fundamentals/exp_00629/001_explicit/index.html).

The continuous path retained 98 of 99 text panels, gained two and lost one. An exchanged generated name with unchanged memory returned only 155 correct cities. Strong evidence for binding in this narrow setup does not imply equivalent accuracy on unseen wording.

## [F630](llm-fundamentals/00630-e5-prefix/README.md) · Test whether the reader uses a hidden distinction

A four-slot prefix preserved the sign of all 192 transfer reversals in hidden states. Qwen got 392/1,024 ownership answers. The damaged control got 440. Neither solved a panel, versus 118/128 with supervised transcription. Intact got both roles right for just 5/512 event occurrences. Keep the actual downstream task as the decision.

Preserve a word-supervised reference. Shortening the record and changing the objective occurred together. Identifiable internal states do not establish individual role recovery.

## [F631](llm-fundamentals/00631-e5-graph/README.md) · Count index maintenance separately from search

HNSW width 32 retained 561/580 old hits at 131,072 windows, averaging 739 comparisons per query. Time retained 267 and Near 199 at 1,010 each. Building the graph cost 428 million comparisons. Counting writes, the graph spent 1.94 times flat work across 6,296 requests. The graph exceeded 1,010 on 19 of 934 final queries. No hard bound. Even exact ranking got all sources for only 14/128 multi-step questions.

Use HNSW width 32 as the current indexed reference. Keep originals and historical access separate. Budget the insertion workload and distinguish observed costs from growth guarantees.

## [F632](llm-fundamentals/00632-e5-dual/README.md) · Do two organizations earn their cost?

Two trees retained 381/580 exact hits against 325 and 291 for single wider trees at 2,020 comparisons. Scattering the same passages reversed that lead. WideNear retained 211 and Dual 127. Dual preserved only 45 across all four placements. The 934 exact rankings stayed fixed. Only 28 of 521 Dual hits after moving the block to the end were waiting leaf roots.

Hold the number of terminal and internal scores constant. One extra grouping can help when old material arrived in a block. Use the dispersed control before deploying on an interleaved stream.

## [F633](llm-fundamentals/00633-e5-second/README.md) · Ask when extra search earns its cost

With half the second searches, low first similarity recovered 56.8% of 114 available old hits. A small score gap recovered 61.2% against 50% by chance. Low missed its 60% target. The gap fell to 53.8% and 50.1% after scattering the same passages. All six policies used 1,415,010 endpoint comparisons. These are offline replays. Neither scattered gap advantage excluded zero.

Verify possible incremental gains and paired oracle limits before interpreting a second search. Placement changed the benefit more than either signal.

## [F634](llm-fundamentals/00634-e5-codes/README.md) · Preserve successful retrieval when compressing keys

Four-bit coordinates kept 8,109 of 8,154 original top-four lookups for 388 bytes per key. Product codes kept 7,596 for 32 bytes plus a 786,432-byte book. One ID from 4,096 choices kept only 3,090. Residual product coding lost 14.14 points against direct coding despite better reconstruction cosine. Reopening 16 originals after four-bit search restored every old win. The full table of original vectors costs another 8,153,088 bytes.

Use the direct per-row scale as a control. Check identical hits, boundary ties and actual reader decisions before relying on cosine.

## [F635](llm-fundamentals/00635-e5-rolecodes/README.md) · Use separate tests for retrieval and understanding

Direct eight-bit coordinates kept 114 of 118 correct ownership panels. Four-bit kept 41 despite 99.45% retention in passage retrieval. All 384 four-bit records were distinct but names degraded. Product codes kept 93.16% of passage hits and zero ownership panels. With a supplied address, residual bytes kept 117 panels and cost another 12 MiB for the dictionary. Storing the eight actual token IDs would cost only 32 bytes per record.

Direct Byte met the retention threshold on these events. Keep the frozen adapter and test the same bytes after real acquisition on replacement names.

## [F636](llm-fundamentals/00636-e5-drift/README.md) · The same bytes can become unreadable

The reader learned 101 of 128 new ownership panels. It kept only 59 of 118 old successes at 16 updates and none at 64. After 4,096 updates it answered 992 of 1,024 new questions and just 14 old ones. The records and both large models stayed fixed. Reloading the original 11.32 MB projection restored every old token decision and both leading scores on raw and byte keys. This required choosing the old version explicitly.

Keep the previous reader beside archived codes until the next one passes a paired survival test. Changing the projection alone erased ownership performance.

## [F637](llm-fundamentals/00637-e5-moments/README.md) · Preserve old outputs without replaying examples

A 528,392-byte second moment of hidden activations kept 112 of 118 Old panels, versus zero with no protection. Full learned 46 New panels and Diagonal 20. Neither reached 60 on New. Even without protection the fixed features gave just 41. The Old advantage over Diagonal did not exclude zero. All 384 Old events and 346 of 384 New matched their five varying tokens at nearest training words. The reader received continuous slots.

Separate an analytic guarantee about the old training distribution from actual success on held-out events. Full and diagonal protection met retention but missed acquisition.

## [F638](llm-fundamentals/00638-e5-lexical/README.md) · A shared word list can restore usable predictions

Using one list of 81 training tokens with the protected projection kept all 118 previously correct Old panels and raised New from 46 to 84. Rotating the predicted names erased every panel. Removing protection lost every Old panel. All words were familiar and the system reconstructed a fixed template. Full and diagonal protection passed the joint criteria. The same pooled vocabulary as a whole returned identical token IDs to the position-specific choices with Full. Addresses were supplied.

The addresses and grammar were given. Verify entire-vocabulary decoding, genuinely unseen expressions and a retrieval path before assuming this scales to a free-form journal.

## [F639](llm-fundamentals/00639-e5-cap/README.md) · Bounded writes make indexed similarity search cheaper on this workload

A graph with hard limits on inserts and reads kept 545 of 580 exact old hits and used 90.83 million scores including writes. Flat used 222.04 million. Limiting search on the stock graph kept its 561 hits. Cheaper graph construction cost 16 net hits. No complete four-record chains were recovered. The bound applies to work at fixed width and degree with preallocated storage. The original stream put old targets early.

Preserve exact originals and the stock graph as controls. The method stores every vector plus links. A cheaper approximate index does not itself solve multi-step reasoning.

## [F640](llm-fundamentals/00640-e5-placement/README.md) · The first placement hid a loss in graph quality

The cheaper graph kept 545, 514, 519 and 517 of 580 old hits in four orders. Only 458 were common, against 528 for stock and 45 for two trees. Each order cost less than a flat scan in similarity scores, but all three new orders missed 522 hits. Dual surpassed the cheaper graph when old targets arrived last. Changing the traversal on the stock graph preserved its hit counts across all orders. Test link maintenance separately.

Do not assume chronology and location are interchangeable with semantic retrieval. A lookup that succeeded before a move might need stronger links after a move.

## [F641](llm-fundamentals/00641-e5-vocab/README.md) · Token identities can be ambiguous in the input table

Full vocabulary admission stopped at 252 of 256 out-of-pool self-matches. In Qwen 1,926 ordinary IDs share 56 input embeddings. All 81 training words passed. Four sampled IDs failed. No ownership questions were scored. Three incorrect choices also differed from the intended vector in one to three coordinates. Keep exact IDs separate from equal input vectors.

Keep the original token for exact quotations. A reconstructed input vector needs its own test of equality and effect on the reader. F644 checks both on the original probes.

## [F642](llm-fundamentals/00642-e5-edge/README.md) · The extra two-step path seldom changes shared retrieval

Preserving two-step paths kept 460 of 580 old hits across all four orders versus 458 before. The change gained 21 and lost 19. The paired interval ranged from −1.88 to +2.74 points. Last and Shuffle missed the 522 per-order target despite fewer isolated passages. All three alternative orders already gave every evaluated old target a semantic incoming link under the previous rule. Connectivity alone does not explain failed retrieval.

Fewer isolated vertices did not reliably improve common hits. Follow actual traversal on identical requests before changing insertion again.

## [F643](llm-fundamentals/00643-e5-continue/README.md) · Falling loss can hide an acquisition problem

On training questions the four-slot reader matched 34 of 64 answers after 128 updates. Text got all 5,376. The required 48 matches were unmet at this checkpoint. Two of eight panels passed. The full comparison stopped before transfer. One alternate wording failed all 16 text pilot panels. Loss fell from 12.27 to 3.05. Two verb and role groups missed their separate floors. The archived final states needed their original stride to reproduce BF16 logits.

Check acquisition on the same eight panels before using a different question or an unseen pair. The frozen teacher alone can fail on a change of wording.

## [F644](llm-fundamentals/00644-e5-canonical/README.md) · Identical reader inputs can have a close competitor

All 337 Qwen probes reproduced the input bytes and every next-token score. Two gaps between distinct inputs were below the required 1e−12. Only 252 of 256 unfamiliar token IDs were restored. The margin check stopped the ownership comparison. All 337 rotations changed the reader scores. For the two close cases the cosine winner was correct, but neither had the prescribed separation from the other.

The shifted control changed every response distribution. The separation failure confines this result to the input test. There are no new answers on the ownership task.

## [F645](llm-fundamentals/00645-e5-expand/README.md) · A second source helps more clearly than the choice of route

A second lookup raised complete evidence on the harder MuSiQue cases from 143/1,165 to 172 following a new link or 166 reading the original runner-up. Only 44 returns differed. The paired interval for Follow versus Parallel included zero. Protected slots blocked 299 of 405 four-source questions. Follow beat its shifted and rank-only controls. Six of seven harder losses against one cue repeated the same title transition. The data include supplied titles and E5 rankings.

The strongest comparison is against another source read at the same cost. Audit actual opportunities to change the outcome and how often a new result evicts needed evidence.

## [F646](llm-fundamentals/00646-e5-acquire/README.md) · More updates revealed memorization of the repeated cases

Four slots learned 60/64 red-box answers at 1,024 updates. They scored 179/448 on the same people and actions with other box colors. The previous checkpoint missed the 48-answer floor by one. No complete panel survived the color change at the end. The 128-step result reproduced exactly. Only the last red checkpoint passed. A larger transfer run remains unqualified.

Keep the same names and relation and change only the color. Check both checkpoints before making a transfer claim.

## [F647](llm-fundamentals/00647-e5-certify/README.md) · Only one new combination of familiar words passed

All 11,520 full-vocabulary choices matched the 81-token pool. The protected projection kept 118/118 old successes and solved 84 New panels. Old names with new verbs passed with 99/128 panels. New names with old verbs failed with 11. Both names survived in 215/384 of those records. On that difficult combination 383/384 verbs preserved direction. The supplied event address, familiar words and fixed grammar limit the result.

An event can be very close in wording and correctly describe the action while losing a participant. Test actor and verb repairs separately before changing retrieval.

## [F648](llm-fundamentals/00648-e5-colors/README.md) · Changing an irrelevant color during training

Training on four box colors raised answers on four unused colors from 99 to 153 of 256 at 1,024 updates. Complete panels rose from zero to five of 32. Red fell from 60 to 48 of 64. Only the final checkpoint passed. At 768 both unused panels came from one pair of names. Only one of those two panels survived to 1,024. All eight pairs were familiar. This does not establish generalization to new people.

Count the same complete panels over time before adding supervision or testing new people. Keep the matched red-only trajectory as the control.

## [F649](llm-fundamentals/00649-e5-pending/README.md) · Keep candidates available after the top results have been explored

Continuing from waiting graph candidates raised common old hits across four orders from 458 to 482 of 580. All 458 survived. The middle-rank control reached 474 at equal scores. The lead was uncertain. Last reached 520, two below the floor. The second graph improved from 460 to 488 but missed its floor by one. On both graphs, all recovered targets arrived by a semantic final link. Extra comparisons and queue work paid for the gains.

The original beam can be full of results we already opened. Additional queue space helped use the remaining score allowance. Test whether chronological edges earn their share of that allowance.

## [F650](llm-fundamentals/00650-e5-actors/README.md) · An oracle isolates the missing actor information

Restoring both original names raised new-name, old-verb panels from 11 to 119 of 128. The repaired reader matched text on all 4,096 choices. Restoring the verb and preposition alone changed no choice. The first name was wrong 162 times and the second 49 in 384 events. This oracle reads the original names with a supplied address. Whether E5 still contains enough information for a learned repair remains open.

The same two names serve both questions. Compare against reversing the truth, substituting a disjoint pair, and flipping the transfer. Keep the oracle separate from the learned path.

## [F651](llm-fundamentals/00651-e5-identity/README.md) · Give the name positions access to the original E5 vector

A direct E5 path into two actor positions raised new-name, old-verb panels from 11 to 87 of 128. It kept 118/118 original successes and solved 120 New panels. Shuffling the added inputs yielded nine on the hard combination. Sending continuous actor vectors yielded 24 versus 87 with closest words. Both mixed groups passed. Input choices were limited to 81 training tokens. The added weights cost 12.58 MB and the packed old statistic 4.21 MB.

The hidden features alone left useful identity information unread. The gain depends on alignment. Check whether nearest ordinary tokens suffice and whether a smaller matrix retains them.

## [F652](llm-fundamentals/00652-e5-deferred/README.md) · Saving chronology for a stall freed semantic scores

Reserving chronological links for a stall raised the worst placement from 520 to 529 of 580 on Cheap. It kept 493 common hits, up from 482 at the same 1,010 scores. Every lookup spent its full allowance on semantic search without using the fallback. The Path graph improved from 488 to 492 with an interval through zero. Both lost Cheap hits had used a chronological link. More edge inspections prevent a speed claim. The primary comparison passed on one fixed archive size.

The strongest bounded endpoint setting used no chronological scores at all. Construction still uses those edges. Measure earlier sizes before dropping the fallback.

## [F653](llm-fundamentals/00653-e5-folded/README.md) · How much of a word choice can be computed in advance?

All 4,608 name choices and 6,144 reader predictions matched F651 under full ordinary token selection. Keeping 81 choices instead allowed a 664,848-byte readout with identical results. The compact matrix only handles the fixed word bank. Both variants retained all errors, including 41 missed panels out of 128 for new names with old verbs. The original name readout used 17.46 MB. All tested words had been available in training. Novel pairings remain open.

The two names only need a small projection when the choices stay fixed. This says nothing about speed through the frozen reader. Test new combinations before adding more words.

## [F654](llm-fundamentals/00654-e5-persist/README.md) · Did the same combinations stay correct?

At 2,048 updates four training colors yielded 199/256 unused-color answers and 13/32 panels against 104 and zero for red only. Eight panels passed both final checks. Only one of the five panels solved at 1,024 stayed correct at every later observation. The varied reader scored 61/64 on red against 64 for red only. The common successes spanned five familiar pairs and four unused colors. Nineteen unused panels still failed.

Changing an incidental detail during training gave a repeatable advantage. A longer history reveals that specific combinations still disappear and return.

## [F655](llm-fundamentals/00655-e5-walk/README.md) · Does an old hit remain available throughout growth?

Semantic search kept 96.21% or more of exact old hits at each of eight sizes. It spent 91.44 million similarity scores with construction, against 222.04 million for flat search. Only 539/580 exact hits survived all eight sizes against 540 with immediate chronological links. Deferral inspected 16.4% more edges. No real fallback occurred. The graph paid 87.09 million scores just to insert records. Multi-source results stayed poor even for exact ranking. One original arrival order.

The score budget held, but some correct answers went missing in between checks. A final total misses those gaps and the changing exact reference.

## [F656](llm-fundamentals/00656-e5-mixed/README.md) · Can familiar people appear together in an unfamiliar transfer?

On previously unpaired people from two learning phases, direct E5 features solved 442/512 combinations across both wordings, against 213 with the earlier readout and 483 on text. The aligned reader missed 41 combinations that text solved. All names were familiar, addresses supplied and the 81-token bank fixed. Supplying the two correct names alone to the earlier readout reproduced every text answer. The small F653 matrix matched all 8,192 name choices.

Yes on most of these controlled transfers. A whole sentence can still lose a name. Verify address selection independently before relying on this as an end-to-end memory.

## [F657](llm-fundamentals/00657-e5-stages/README.md) · Where did masked training help search?

Across six orders of changing search decisions, the middle cut accounted for 32 of the 35 extra article hits from predicting the true hidden paragraph. On open histories using that training at the last two cuts yielded 379/470 against 372 for the displaced targets and 376 for changing only the top. Both paired intervals included zero. Keep the mean reference at 388. Replaying all eight score combinations locates the improvement without exchanging hidden states between models.

Switch one decision at a time on independently constructed trees. A better final result can coexist with a weaker opening cut.

## [F658](llm-fundamentals/00658-e5-quant/README.md) · Can a four-bit index preserve exact hits?

At 131,072 passages four-bit E5 keys kept 545/580 exact old hits at 16.96% of raw graph storage. Building and searching cost 89.13M scores against 122.42M for a scan. Raw graph search retained 558. The compact graph never scored 32 of its 35 misses at the base. Runtime still expanded every key to float32. The independent loader restored every byte of the expanded graph from 71,821,912 bytes. One insertion order passed the 90% floor.

It clears the floor in the first order. Raw reranking could fix only three missed old references. Change placement before optimizing the final sort.

## [F659](llm-fundamentals/00659-e5-slots/README.md) · Does freeing a result help a second read?

On larger MuSiQue pools, releasing a protected result changed 31 hard returns but completed one set and broke one. Both rules recovered 143/1,165. The new slot made 18 additional misses repairable in principle. A matching title occurred for only 39 repairable cases under either rule. Following a first link beat rereading the E5 runner-up by nine complete sets with either rule. That difference remained uncertain on the original pools.

The bottleneck in this comparison is the set of matching titles. Pooling distractors left the same hard-case count for both replacement rules.

## [F660](llm-fundamentals/00660-e5-held/README.md) · Did four slots learn a transferable relation?

The four-slot projection solved 13/32 practiced pair and unused color panels but 0/232 when familiar people had new partners. Text solved all 232. On those new pairings the four-color answer count fell from 410 to 367 of 1,856 between 1,024 and 2,048 updates. No new pair was solved even on practiced colors. All four checkpoints replayed exactly. Separate 37 unpracticed combinations within normalization from 21 excluded even there.

Color generalization on practiced pairs did not extend to other combinations of those people. Test partner variety with fixed exposure per person.

## [F661](llm-fundamentals/00661-e5-orders/README.md) · Does the first compressed result survive arrival order?

Four-bit retrieval kept 545, 514, 520 and 529 of 580 exact hits. Last and Shuffle fell below the 522 floor. The same-ID intersection fell from 493 raw hits to 460 compressed. Even perfect ranking of the Last candidates could reach only 519. Each compact file used about 17% of the raw bytes. All actual score totals cleared the limit. The worst-case allowance exceeds the exhaustive endpoint bill.

Four bits miss the retention floor twice. The compact graph rarely visits the missed target, even when its compressed vector is good enough for flat search.

## [F662](llm-fundamentals/00662-e5-cues/README.md) · Can the reader find the event to read?

A hand-coded index of recovered names, roles and colors chose 8,099/8,192 right events. It preserved 418/442 previously solved combinations with the address hidden. The archive boundary, grammar and question forms were supplied. Familiar names appeared with new partners. This did not test automatic role discovery. E5 put the right record in its first four on 8,189 requests, but ranked it first 4,357 times and solved only one 16-request combination with correct evidence.

The learned words can support a manually specified role index on these examples. A natural next step is to ask the reader about the known person within the E5 shortlist.

## [F663](llm-fundamentals/00663-e5-six/README.md) · Can a modest increase in precision rescue the graph?

Six-bit graphs kept 557, 533, 536 and 538 of 580 exact old hits in four orders. All cleared the 522 floor at about 22.9% of raw disk size. Only 492 of the same hits survived every order against 493 raw and 460 at four bits. The native graph still expands to 504.5 MB. The exhaustive six-bit scan retained all 580 exact old hits. Every graph miss was absent from the scored candidates.

The six-bit candidate passed this disk and retention test. Changing the final sort cannot recover any of its missed exact old hits.

## [F664](llm-fundamentals/00664-e5-partners/README.md) · Does rotating partners help with new combinations?

Rotating partners raised the four-slot reader from 150 to 296 correct answers out of 672 on excluded pairs and unused colors. It solved 0/84 complete panels. Giving the first answer for both questions also scored 296. Text solved every panel. Absent prior partners fell from 109 responses to one, while the other actor was chosen 298 times.

Partner variety removed an old association error. The model could still name the same participant for both roles.

## [F665](llm-fundamentals/00665-e5-confirm/README.md) · Can a reader ask a useful intermediate question?

Checking the known participant in four E5 results raised grounded answers from 4,288 to 7,994 of 8,192 and complete combinations from 1 to 409 of 512. Wrong-role confirmation solved zero. A hand-written role and color key within four solved 429. Every archive had an answer. The frozen reader had 440 complete combinations available within the shortlist and 442 with the address supplied.

This check uses a known role to choose among events. It assumes that a valid source exists and the first search nearly always includes it.

## [F666](llm-fundamentals/00666-e5-absent/README.md) · Can a known person authorize an answer?

Checking the known role grounded 7,974/8,192 answers but rejected only 3,723/8,192 matched deletions. The role and color rule grounded 8,026 and rejected 8,158. Of 4,469 false accepts with the role check, 4,387 had the right person and role but the wrong color. The rule also changes the role readout. Just two of 512 complete sets passed both tests for all 16 cues with StrictRole. Rule4 passed 417.

The same person and action frequently occurred in a different event. A second known attribute could rule out many such answers.

## [F667](llm-fundamentals/00667-e5-colorcheck/README.md) · Does an additional known attribute exclude a plausible substitute?

Adding one predicted color token to the same role check raised rejection from 3,723 to 8,133 of 8,192 and grounded answers from 7,974 to 7,982. The color token was correct on all 4,096 records at a fixed position. The full grammar rule solved 56 more pairs. The check gained 4,326 paired successes and lost none against role alone. Switching color or reversing the known role solved zero pairs.

This is evidence for checking multiple facts when available. Discovering them from unstructured records is still an open problem.

## Warming up the tree during reasoning

**Idea for later · 1 January 2027** · Opening a branch could also prepare
its attention keys and values for the next reasoning steps. A first
cue might reopen a chapter, the next one a character, then a detail.
Keep the opened material available while the same line of reasoning
continues. Use one working context. Let each new query decide what to
attend to and which branches need another level of detail.

For one attention head, a new reasoning step uses
`softmax(Q_now @ K_visible.T / sqrt(d_key) + mask) @ V_visible`.
The new **Q** expresses what the reader needs now. The stored **K**
vectors help determine which material matches. The stored **V** vectors
supply the information mixed into the result. Old queries do not enter
this calculation. For example, "who was with Lily?" and "where did
they go?" can read different details from the same cached chapter.

* Keep the inexpensive search index for every branch. On opening one,
  compute the **reader's per-layer K and V** for the selected summary
  tokens or source text, and keep them in a bounded cache. A retrieval
  embedding or E5 mean alone cannot stand in for the reader's K and V.
  Recompute Q and attention scores on each step. A warm branch saves
  repeated processing but still costs attention work when consulted.
* Start with an immutable prefix in the current reader context. A
  decoder's later-layer K and V generally depend on earlier text, its
  order, attention mask and positions. Reuse only a matching prefix and
  model revision. If a branch moves or the prefix changes, rebuild the
  affected suffix. For reuse across unrelated prefixes, test a separate
  memory encoder with cross-attention and stable local positions.
* Track branch content, summary and encoder versions, reader weights,
  positions and visible cutoff. Invalidate affected entries after edits
  or weight changes. A new child invalidates a revised parent. Eviction
  removes cached computation while retaining the source and index.
* Test a multi-step return to the same evidence, a switch to a different
  thread and a correction. First match cold recomputation on identical
  evidence and check logits within numerical tolerance. Change one earlier
  fact as a stale-cache control. Compare cold, warm and equal-byte recent
  caching on repeated prefill tokens, latency including the first lookup,
  cache bytes, hit rate and grounded answers. Then ask separately whether
  spending saved compute on deeper retrieval improves reasoning.

This is a proposal. The E5 parent comparison measures retrieval only.

## A rolling attention cache for the continuous stream

**Proposal · 1 January 2027.** Keep one context and two kinds of
retained positions in its attention cache. A ring buffer holds recent
tokens. A small number of positions hold summaries that should stay
accessible longer. Keep the originals in the searchable archive.

At inference, for each new token and each causal layer, compute its Q,
K and V. Let the new Q attend to allowed keys including its own, mix
the corresponding values and pass the result to the next layer. Keep
the K and V for future tokens. Earlier queries have already produced
their outputs. Reuse storage with a circular write pointer. The slot
number in the buffer and the token's position in the stream are distinct.
See the [KV cache explanation](https://huggingface.co/docs/transformers/en/cache_explanation)
and the [rolling buffer in Mistral](https://arxiv.org/pdf/2310.06825).

For example, after reading A B C D, an old block A B can leave the
window. Append a new summary S(AB) at the current time. Keep C and D
as they were processed and let the next token read C, D and S(AB).
Record which part of the past S describes. The model has continuously
experienced the original events. C and D can still carry their influence.
Replacing the original prefix with S and asking what C and D *would
have meant under the shorter prefix* is a different calculation. Exact
agreement with that fresh read requires recomputing affected states.

With W recent positions and M retained summary positions, attention
scores at most W + M keys per head per step. This requires a kernel
that reads only those positions. O(N log N) total attention work is
possible if the number of visible positions is O(log N) at fixed
model width and depth. Account separately for producing summaries,
retrieval, memory writes and any rebuilding. Reuse assumes fixed
weights and consistent positional encoding. Invalidate affected
cache entries when a model changes.

**Test for later.** First require an exact match to the same causal
window mask evaluated without caching, including wraparound. Then
compare recent tokens alone, a few retained initial tokens as in
[StreamingLLM](https://arxiv.org/abs/2309.17453), and summary tokens at
the same total number of positions. Distinguish the cost of reading a
summary from writing it back to memory. Measure prediction, corrections,
recovery after interruptions, latency and bytes. [Compressive
Transformer](https://arxiv.org/abs/1911.05507) is a related approach
to keeping a compressed record of older activations.

## Rewind a draft and restart with a cue

**Proposal · 1 January 2027.** Save a point in the single working
context just before starting a draft. If writing reveals that a
digression is unnecessary, keep one useful instruction outside the
draft, return to that point and append the instruction as a new cue.
The model can then try again without having to read its discarded prose.

> **Before** · Draft a note about Friday's visit.
> **Discarded draft** · A long history of how the visit was arranged.
> **Cue after rewind** · Give the arrival time and entrance only.
> **Second attempt** · Arrive at 10 on Friday. Use the east entrance.

For a causal Transformer with unchanged weights, earlier positions
do not depend on the draft. A [dynamic cache can be cropped](https://huggingface.co/docs/transformers/en/internal/generation_utils#transformers.DynamicLayer.crop).
Keep the prefix keys and values at every layer, restore the logical
position, visible summary set and mask, and drop the draft's suffix.
Keep the boundary logits or recompute the last prefix token if generation
resumes without a cue. Restoring the sampler state as well helps reproduce
a retry. A deterministic retry without a new cue can repeat the same mistake.

A [rolling cache](#a-rolling-attention-cache-for-the-continuous-stream)
may have overwritten earlier slots. Moving its pointer back cannot
recover them. For short drafts save the overwritten entries and their
positions until the draft is accepted. For longer rewinds restore an
earlier checkpoint and replay the necessary history. A summary alone
allows an approximate restart. Editing in the middle requires replay of
any later tokens we choose to keep.

Keep incoming observations in a queue during the draft and replay each
one once in order on restart. If the real arrival time changed while we
were writing, the correction must survive the rewind. Keep draft-only
summaries and memory writes tentative until acceptance. Rewind cannot
unsend a message, undo an action or reverse weight updates.

**Test for later.** Compare keeping the whole draft, rewinding without
a cue, rewinding with a short cue and starting fresh from the same prefix
plus cue. Check next-token scores against fresh computation, including a
wraparound and an intervening correction. Measure whether the rewrite
keeps required facts, drops the digression and avoids repeating it.
Count saved cache bytes, replayed tokens and time per accepted answer.
