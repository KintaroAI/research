# Returning to an interrupted activity

[Resume](REUSABLE_PREDICTORS.md#where-to-resume) · [Earlier frozen reader tests](FROZEN_MEMORY.md) · [Transfer replay](/home/user/data/research/2027-01-01-continuous/transfers.html)

We want one live context. As observations arrive, write records with
their original evidence. When the question changes, use an answer to
find the next record. Keep earlier versions accessible. The practical
test is to restart, inspect the evidence available at the time and
change a relevant event to see exactly which answer changes.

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
searchable in your notebook. The study suppresses the 16 possible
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
a label you actually know. New observations extend an enabled index
in the same transaction. Each search can use `--at N`.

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
  in both the reading view and the original. That last check happens
  after the model answers. It cannot establish that the passage itself
  was the right one. A wrong memory can contain a plausible name.
* CPU search and source checks still access text. Saved notes do not
  replace the original. Personal notes keep names in search. The F609
  study deliberately masks its 16 names for ranking and uses saved
  token IDs. The CLI re-encodes the note text, so use the study scripts
  for exact reproduction. Each command loads the model only when
  needed. Use shorter inputs if a neural prompt exceeds its token
  budget. Summarization allows 12,288 input tokens per batch, ranking
  4,608 and answering 6,144.

## Try a transfer on the CPU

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
