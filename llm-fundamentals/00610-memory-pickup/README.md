# F610 · Pick up an activity and follow a changing fact

[Plan](../tasks/00598-memory-pickup.md) · [Entry checks](../tasks/00598-memory-pickup.json) · [Explore the 384 stories](/home/user/data/research/2027-01-01-continuous/pickup.html) · [Try the notebook](../../CONTINUOUS_MEMORY.md) · [Results](/home/user/data/research/llm-fundamentals/exp_00610/001_pickup/)

**A book hint helped the reader return to the right story.**
With that hint and roughly 50 returning words, the batched study recovered
the earlier passage, the right person and their current visit in
**339/384 stories (88.28%)**. Searching across books solved **115/384
(29.95%)**. A strict win had to survive both names, both option orders
and both assignments of the new cities, with both evidence addresses
correct. We gained 224 stories and lost none. The paired difference was
58.33 percentage points, with a 95% interval of 53.39 to 63.02. Both
the 75% target and the positive lower bound passed. The live command
got **336/384** on the stored history alone. See the
[deployment check](#reopening-the-real-notebook) for the differences.

**Keep the originals.** Short notes helped decide *which* originals to
read. On the same hinted list, reopening four kept **339 of the 345**
wins from scoring all 16 originals, using 60.69% of the ranking inputs.
Writing the notes was expensive. At this query volume, even generating
only the ranking notes brought the combined writing and ranking count to 10.11 times
the token cost of ranking the originals. The direct test of answering
a question from a note and two visits was inconclusive.

### What recalling a story looks like

In [story 10](/home/user/data/research/2027-01-01-continuous/pickup.html#10/hint/final/0/0/hint),
the early words leave the source ambiguous. More text recovers observation
**#5516**, where Anna and Ben are playing with blocks. Ben is the link.
The updated visit **#16411** says Chicago. Switch the character to Max,
then swap the two cities. The passage address should stay fixed. The
answer must follow each edit. On the original timeline you can also ask
where Ben was before the update.

More text sometimes hurts. Try [story 22](/home/user/data/research/2027-01-01-continuous/pickup.html#22/hint/final/0/0/hint)
and [a dropped name](/home/user/data/research/2027-01-01-continuous/pickup.html#13/hint/final/0/0/oracle).
These are open development examples.

## One stream, two kinds of observations

* Use the 408 open F325 TinyStories interruptions from shards 36–41.
  Hold out 24 for setup. Score the remaining 384, 128 in each original
  gap band. The full return is 41–59 words, median 50. End before the
  second name mention. Retain the two 8-word cues with no search terms.
  The F413 examples used by [F609](../00609-memory-note-rank/README.md)
  are separate. The background pool excludes 28,385 existing document
  hashes and checks 624 name templates. The closed exam stayed sealed.
* Start with 16 earlier visits and 16,384 interleaved passages. Write 16
  revised visits, then 49,152 more passages. All target passages and
  two named distractors per target are present in the first window.
  Keep one spelling and one calendar in the actual notebook. For scoring,
  change one character's name at a time and separately swap the pair's
  updated cities. Old visits and all other records stay fixed.
* A book label is an **explicit eight-bit hint**. The 256 balanced
  synthetic books grow from 64 to 256 passages each. The target and
  both foils share the same book. Other contents are mostly unrelated.
  With a hint, score up to 256 visible originals in the book by word
  overlap and prefix frequency. Without a hint, use F609's spaced word
  and word-pair postings, up to 192 reads before rescoring candidates.
  The two paths differ in both information and search procedure. We
  cannot assign the whole gain to the label alone.
* Take the top 16 by lexical score. Judge each note by the mean negative
  log likelihood of the **already observed** return. Reread the best
  four originals the same way and keep the lowest loss. Ties use the
  earlier lexical rank. Exclude the 16 candidate names from the index
  and replace them with Alex in ranking views before generating notes.
  The writer sees only its own earlier passage. The ranker never sees
  the question, name choices, correct address or visits.
* Only after selection, ask frozen Qwen2.5-3B-Instruct to choose a name
  from the original in both option orders. Follow it only on agreement
  and literal presence. Read the latest visible city by exact key. A
  wrong passage, missing support, stale version or refusal fails.
  Every probe is independent. Answers do not become observations.
  The calendar swap tests a deterministic lookup of the chosen
  name. It requires no further model decision.
  The study batches independent prompts. The notebook exposes the
  same retrieval path as one request at a time.

Use one order, seeds 6101 and 6100 for pilot and main, 6103 and 6104
for visits. Intervals resample whole stories within bands, 5,000 draws
with seed 6102. They condition on this single archive, order and
mapping. Eight name pairs share 32 visits. Lily and Lucy appear as
the options on 187 of 384 returns. These are open examples. We
cannot establish what the frozen model encountered in pretraining.

## How the decision changes

Number of correct source addresses out of 384. We ask the name and
follow the visit only at a full return. There the strict score equals
the source count for these paths.

| Visible passages and cue | Unhinted shortlist | Unhinted winner | Book shortlist | Book winner |
|---|---:|---:|---:|---:|
| 16,384 · full | 193 | 176 | 364 | 355 |
| 65,536 · 8 words | 19 | 15 | 194 | 171 |
| 65,536 · 24 words | 79 | 69 | 291 | 276 |
| 65,536 · full | 127 | 115 | 346 | 339 |

| Change | Hinted switches | Fixed | Lost | Unhinted switches | Fixed | Lost |
|---|---:|---:|---:|---:|---:|---:|
| 8 to 24 words | 213 | 119 | 14 | 356 | 56 | 2 |
| 24 to full | 100 | 68 | 5 | 300 | 62 | 16 |
| 8 to full | 218 | 175 | 7 | 368 | 104 | 4 |
| Same full cue, archive grows fourfold | 42 | 2 | 18 | 230 | 4 | 65 |

A switch can exchange one wrong address for another. With the full cue
the hinted results by band were 106, 115 and 118 out of 128. Of 45
failures, 38 missed the top 16 and seven fell outside the four reopened
passages. All 339 that reached the four were chosen. Globally, the
correct passage appeared anywhere among candidates only 161 times.
Keeping 64 instead of 16 reached 153 and solved 128 after reopening
four. Scoring all 64 originals solved 150 at 5,198,940 inputs.
Widening the final reader cannot recover a missing candidate.

One weakness matters for real interruptions. Every hinted win shared
some indexed term between the target and full return. None of six
zero-overlap cases succeeded. The archive has exactly enough room in
each 256-passage collection to include the oldest record. A larger
book can lose it again. Free paraphrases and genuine project histories
remain untested.

## What notes buy after they exist

Same 16 hinted candidates, same final cue. Inputs include each repeated
cue, separator and past tokens for the next-token scores, before caching.
The lexical pass still reads text on the CPU.

| How the winner is selected | Correct sources | Model ranking inputs |
|---|---:|---:|
| First lexical match | 239 | 0 |
| Score 16 notes | 299 | 461,212 |
| Score first four lexical originals | 296 | 333,606 |
| Score 16 notes and reopen two | 323 | 626,760 |
| Longest lexical prefix fitting each four-reopen budget | 327 | 750,442 |
| **Score 16 notes and reopen four** | **339** | **801,957** |
| Score all 16 originals | 345 | 1,321,316 |

Reopened originals cost 340,745 inputs on top of the notes. Of 345
full-list wins, six were lost and none gained. Retention was 98.26%
(96.76–99.43%). Input share was 60.69% (60.03–61.36%). The 95%
retention and below-75% input targets both passed. The alternative
with the same per-query ceiling read 3,537 original passages, 9.21
per request, and left 51,515 positions unused because another passage
would not fit. Four reopens gained 18 and lost six against it, a net
3.125 points (0.78–5.73). Against the first four lexical originals
the difference was 11.20 points (7.55–15.10).

This advantage depends on how candidates arrive. On the unhinted
list the same-ceiling lexical control scored 116 versus 115 for four
reopens, and all 16 originals scored 126.

### Charge for writing as well

Each row below includes the same 801,957 ranking positions. Count a
generated token including a stop as one unit for this illustration.
Divide the one-time writer charge by the average savings of 519,359 /
384 units per return to estimate the number of similar queries needed
to break even on a fixed archive.

| Views written | Prompt units | Output units | Total with ranking | Break-even queries |
|---|---:|---:|---:|---:|
| Masked notes for ranking only | 11,572,208 | 990,347 | 13,364,512 | 9,289 |
| Masked and natural notes, sharing identical prompts | 18,820,017 | 1,609,297 | 21,231,271 | 15,105 |
| Both plus test name edits | 18,890,858 | 1,615,456 | 21,308,271 | 15,162 |

Generation and input processing have different costs. This accounting
excludes the shared index, answer prompts, storage and changing task
mix. These counts do not establish a wall-clock speedup. The hinted final name check alone
used 409,856 inputs across both spellings and option orders, versus
411,800 for the all-original winners. The full hinted CPU screen read
98,304 originals. The global path made 72,651 posting reads before
rescoring 65,089 candidates.

## Why correct evidence matters

With the true source supplied, the model plus lookup and a literal
name count plus lookup both solved 384/384. Counting names on the
selected originals matched the strict score on every route. The
reading step has a simple shortcut. The study tests finding evidence
and using the right version. It cannot establish general reasoning.

On the stored spelling and schedule the measured hinted route accepted
355 of 384 queries, including 16 wrong passages. Nine of those still
gave the right city by accident. It declined 29. With a wrong book the
lexical winner led to 99 accepted answers, 45 lucky. The newest passage
in the right book led to 81 accepts, 35 lucky. Both controls had zero
strict wins. Looking up an outdated visit failed all 384 even from the
right source. The damage controls are deliberately incompatible with
the required addresses. Zero strict wins there alone says little about
whether the reader notices a mistaken hint.

### Can one prompt use a summary and two visits directly?

Give the model the selected view and both visit lines. Require the
correct first token and support under both spellings, both line orders
and both assignments. Each cell counts complete stories out of 384.

| View | True source supplied | Hinted winner |
|---|---:|---:|
| Full passage | 240 | 209 |
| Natural note | 160 | 139 |
| Note with extracted names | 177 | 152 |
| Extracted names alone | 282 | 246 |
| Literal original name followed by exact lookup | 384 | 339 |

The direct full-text baseline scored 240, below its required 288.
**Inconclusive for replacing originals with notes.** Natural notes
kept 130 of those 240 wins (54.17%, interval 47.83–60.58%), lost
110 and gained 30. The target was 90%. Notes omitted the required
name in 82 of 768 spelling views. Only 341 complete pairs could be
joined by a literal read of the note. A list of names alone was the
strongest direct prompt. Direct and linked decisions have different
inputs and costs. For all policies see the ranking section of
`run/scores.json` and the direct input counts in
`run/diagnostics-v2.json`.

### A clue to when the reader should ask for help

After scoring, sort requests by the difference between first and
second original loss among the final four. With a hint the bottom
quarter got 51/96 correct and the rest got 288/288. The highest
unhinted quarter got 95/96. **Exploratory only.** These groups were
formed after seeing results. They offer no calibrated threshold for
a new question, especially if the correct book is absent. Test a
fixed clarification policy on fresh interruptions, wrong books and
paraphrases. Compare against asking for more text at a fixed time or
on a matched fraction of random turns.

## Verification and reproduction

The pilot checked 24 different stories, 48 foils and 2,080 observations.
The supplied-source name task and the single-name city fixture each
passed 24/24, eight per band, above 22 overall and six per band. They
covered all 16 names. The two damaged paths had zero strict wins. Checks
also changed source numbers, visit numbers and visit subjects, validated
all cue boundaries and both spelling masks, enforced the input ceilings,
and compared the suffix loss to a separate double-precision calculation.
The main run was admitted after a 252.5-minute estimate including replay
and verification reserves. The preflight checks and all scores are in
`pilot/preflight.json` and `{pilot,run}/scores.json` under the results.

The independent CPU audit rebuilt the panels, directory, cutoffs, routes,
token counts, rank decisions and outcomes from the measured outputs.
The repeat on GPU 0 matched all 16 saved files in each split byte for
byte. The 95.71-minute main pass after loading used one RTX 3090,
Qwen2.5-3B-Instruct (3,085,938,688 parameters, revision
`aa8e72537993ba99e69dfaafa59ed015b17504d1`), bfloat16 SDPA, PyTorch
2.10.0+cu128 and Transformers 5.2.0. Peak allocated memory was 9.14 GB.

| Work during the measured pass | Volume | Seconds |
|---|---|---:|
| Index both windows | 2,007,556 word and 16,081,346 pair rows, 909,570,048 bytes | 144.88 |
| CPU search | Four return points | 40.00 |
| Write notes | 105,427 distinct prompts within windows, mean 14.32 output tokens excluding stops, none capped | 3,106.21 |
| Rank candidate views | 133,920 scored sequences, 16,606,493 input and 6,085,568 target positions | 1,894.36 |
| Read names and answer city prompts | 16,660 calls after sharing identical prompts within stages | 304.73 |

Other time includes constructing the stream and saving records. See
`run/timing.json`, `run/diagnostics-v2.json`, `audit.log` and
`run-verify.log`.

### Reopening the real notebook

The 945,434,624-byte SQLite export has all 65,536 original passages, two
note views per passage and 32 visits, with no query bank or test answers.
Using saved neural calls, the public notebook reproduced all 1,536
searches and 768 name and visit decisions. This checks the translation
between passage ordinals and the shared observation clock.

[Live check](LIVE.md). The 24-story pilot reproduced all 24 final
choices and decisions, of which 22 were correct. The main check used
a local copy, one loaded reader, one command per request, the stored
spelling and actual calendar. The first request took 10.99 seconds.
The full sequence took 500.54 seconds. Times below are warm requests
including command processing and excluding note generation.

| Request | Same reopened set | Same winner | Live correct source | Median, p95 in seconds |
|---|---:|---:|---:|---:|
| Earlier full | 337 | 381 | 355 | 0.368, 0.485 |
| Eight words | 335 | 374 | 171 | 0.195, 0.325 |
| 24 words | 332 | 380 | 275 | 0.249, 0.371 |
| Final full | 327 | 381 | 336 | 0.390, 0.552 |

All 1,536 requests agreed on the lexical shortlist. In 20 the selected
passage changed, eight with the same four originals. On the final 384
requests the live reader accepted 352, including 16 wrong sources,
and got **336/384** exact source and visit decisions right. All 715
accepted names across the two full returns were present in the
selected passage and led to the correct version for that person.
These live counts cover only the stored history. The 339/384 strict
result above comes from the batched intervention study.

In all three lost final decisions (stories 339, 367 and 383), the true
note moved from fourth to fifth. The live fourth-to-fifth loss gaps
were 0.00565, 0.01158 and 0.00017 nats per token. Re-encoding text
changed the token IDs of 26 natural and 25 masked notes. Only 8 of
24,576 ranked notes had a changed encoding and none coincided with
a changed winner. Reconstructed cue and original tokens matched.
Different batch shapes are a possible cause. Live tensors were not
logged. A future test could vary how many passages to reopen when
the scores around the last slot are close. This is a separate issue
from uncertainty between the top two after reopening.

The [story viewer](/home/user/data/research/2027-01-01-continuous/pickup.html#339/hint/final/1/0/hint)
shows both fourth and fifth in the recorded live and batched requests.
The browser checks used Chromium at seven widths from 320 to 1,366
pixels, covering all 1,536 live requests, 3,456 study selections,
1,920 name and visit lookups and 6,144 direct views. The separately
recorded live requests repeated byte for byte in a fresh process,
including the changed decisions.

### New observations while summaries are pending

We also rebuilt the same histories through the public command,
alternating individual writes and idle turns of up to 32 passages.
The writer committed each group independently. We restarted it with
a backlog and again after each window. While new summaries were missing,
the default request failed explicitly. With `--pending source` the
same request ranked every shortlisted original and agreed exactly
with the original-only command. These were maintenance checks on
known text, with no credit toward the study scores.

| Archive | Passage writes | Visits | Pending checks | Natural notes changed | Masked notes changed | Either changed |
|---|---:|---:|---:|---:|---:|---:|
| Pilot | 2,048 | 32 | 8 | 458 | 498 | 681 |
| Main prefix | 16,640 | 32 | 65 | 3,848 | 3,863 | 5,595 |

The pilot qualified the larger rebuild. After 16,384 main passages
the remaining full rewrite was projected at 8,981 seconds including
reserves, beyond the planned cutoff. We followed the first-window
stop, adding the 16 revisions and one more 256-passage block. The
incremental main test covered about a quarter of the full archive.
It took 1,904 seconds through the last restart, including 1,369
seconds in 521 summary commands. All 501,766 word postings,
4,005,983 word pairs, visits, original passages and note source hashes
in that prefix matched the export. The full export also passed a
read-only check of all 256 pages of activities and 96 historical fact
requests. See `browse.json` and `writer/checked.json` in each split.

The changed notes were **new generations** from the same passages.
No stored note changed when read again. The batched writer groups
large windows by length, including edited views for the scoring
controls. The incremental writer sees groups of 32 and no edited
views. Both use greedy decoding, the same instruction and weights.
Changed batch composition can affect numerical scores. This check
does not identify an individual operation responsible or measure
whether a changed sentence has the same meaning.

### How much does regeneration matter?

We put the two notebooks at the same early cutoff, observation
16,400. We replayed the same 384 complete fragments, name options
and visit lookup. Both used the stored spelling and calendar. The
lexical list was identical in every request. In the first window
3,806 of 16,384 masked notes differed. Of the 6,144 notes read,
1,431 changed, affecting 380 requests.

| First-window returns | Same export, live | Incremental, live |
|---|---:|---:|
| Right source and current visit | 355 | 352 |
| Accepted a visit | 363 | 362 |
| Accepted from the wrong source | 8 | 10 |

The four reread addresses changed as a set on 163 returns. Eight
winners changed. Four of those changed the name or whether the system
declined. Two kept the same name and two remained declines. There
were four lost successes and one gain. The 24-case pilot changed
12 sets and one winner, with 23 correct in either notebook.

[Inspect the eight changes](/home/user/data/research/2027-01-01-continuous/index.html#regenerate).
For story 20, observation #11526 changed from a family **planning**
to stop for ice cream to a family that **stopped**. Its rank fell from
first to sixteenth. Five shortlisted notes changed on that request,
so the wording of one sentence cannot by itself explain the outcome.
In story 207 the chosen person remained Ben but the source switched
to a different Ben story. Evidence checks catch that mistake.

Taking a snapshot preserves existing note strings. From a checked copy
of the export, the final command replayed all 1,536 saved request and
result records byte for byte. On the incremental archive the 384
early records matched their counterparts from its own snapshot.
This compares serialized command and result logs. Database headers
and request times can differ. Both pilots also reproduced their
saved logs. See `restore/checked.json`, `live/checked.json`,
`live/diff.json` and the [restoration procedure](LIVE.md).

### Preserve the grouping when regenerating

An idle turn may arrive after only 17 new passages, then another 55.
With `summarize --whole-batches`, the first turn leaves those 17
waiting. The next one can summarize the first 64, with eight left.
A fact never takes up a position in a group of 32. Smaller work
budgets can defer another group. While waiting, the caller can use
the originals.

We cleared only the generated notes in a disposable copy of the
incremental database. The command saw irregular observation cutoffs
and work limits, with a clean process restart halfway through.
At the end we allowed an uncapped catch-up, then required one more
request to write nothing. All original text, visit records, source
digests and **both views of every note** matched their saved values.

| Same grouping, new idle times | Passages | Limited turns | Turns with work waiting but none done | Changed notes | Seconds |
|---|---:|---:|---:|---:|---:|
| Pilot | 2,048 | 26 | 10 | 0 | 175 |
| Main prefix | 16,640 | 197 | 66 | 0 | 1,388 |

The turn counts exclude the two final checks. See
`groups/checked.json`, `groups/schedule.json` and `groups/changes.jsonl`.
This verifies a consistent schedule on this machine and software.
It cannot guarantee the same result under new kernels, a new writer
or a new device. Preserve a snapshot when exact text matters.

### Accepting observations while the GPU works

Two processes used one local file. The foreground console protocol
appended passages and fact updates and read originals on the CPU.
The other process held the only model. It summarized already committed
passages up to a fixed cutoff, then waited for the next command.

**First attempt failed.** On the very first block the background
command reported a locked database. The foreground had saved and
read 512 passages. We kept the failed logs in `pilot/overlap-failed`.
SQLite admits only one write transaction at a time. The fix lets
the summarizer try to acquire that slot every two milliseconds within
the existing wait budget. Once a transaction begins, it runs once.
The long generation step happens outside that transaction.

On the same check from scratch, **1,611 of 1,792** new passages were
both committed and read back after the first group of the preceding
block was visible and before the last group was visible. Each of
the seven overlapping turns included such writes. The other 181
also succeeded. The appender read both versions of all 16 people's
visits while the second block was in progress. At the end, all
2,048 originals, 32 visits, 58,957 postings, 495,038 pair entries
and both views of every note matched the sequential pilot.

That check took 195 seconds. See `pilot/overlap/checked.json`.
It tests whether the processes can overlap on this local filesystem.
Commit times varied substantially. A long lock can still time out.
Use one appender and one summarizer. A command blocks its own
process. No scheduler, simultaneous neural calls or extra model
contexts were involved.

The terminal also has a combined `timeline` and optional `--if-at`
on writes. A CPU test stopped a disposable child process after a
committed fact and during a subsequent transaction. Reopening
recovered the fact, rejected a duplicate guarded update and discarded
the uncommitted passages. A separate test let two writers contend
for the same number. Only one succeeded. This does not establish
durability during hardware failure.

### A retrieved record and a drafted answer are different claims

`./memory --demo` deliberately supplies Lily as the key. The optional
`./memory --demo --reader` chose Lily from the two options and gave the
model the fishing passage #1 and the old visit #2 or the new visit #6.
It asked for the missing city at cutoff 1. Both drafts omitted the
requested source numbers. The first claimed that the boat set off
*from Boston*. The stored fact only places Lily there. The second
correctly says she is visiting Chicago. See `demo-reader-final.json`.

The notebook presents observations and unverified drafts separately.
It flags missing or unexpected references, which cannot establish
that a statement follows from a source. A query or a generated answer
never writes itself back to the notebook. These drafts have no role
in the scored experiment. For a message requested with `--question`,
an exact tie for first, no matching words in a lexical search,
ambiguous names or missing facts can trigger a request for clarification.
The measured raw name protocol has fewer safeguards. No threshold was
chosen on these results.

The [notebook guide](../../CONTINUOUS_MEMORY.md#how-work-grows-with-the-archive)
gives the search caps. With fixed input sizes, number of writer
versions, requests per event and candidate budgets, online archive
work over N observations is O(N log N) with O(N) stored records.
Model attention inside each bounded prompt remains dense. Retaining
all originals, generating short notes and maintaining the optional
pair index have material costs. Full audits and snapshots are separate
maintenance operations.

### Check the application outside the repository

The terminal suite passed all 61 tests. The seven native test
programs also passed. The packaged Python command ran without site
packages for the CPU demo, console, streaming, timeline, guarded
updates, history and snapshot tests. With the same local neural
environment, the extracted command reproduced all 96 pilot and
1,536 main command and response records byte for byte, both before
and after adding the timeline and write guard. The [interactive
timeline](/home/user/data/research/2027-01-01-continuous/index.html#timeline)
shows the CPU demo at seven cutoffs. Its controls and the links across
26 offline pages passed the browser checks. Repeating the concurrent pilot
with the timeline and write guard available completed 1,658 of 1,792 write and read pairs
during backfill in 184 seconds overall. The final notebook again
matched the serial pilot. See `app-check/pilot/overlap/checked.json`,
`portable-first.log`, `portable-final.log`, `frontend-final.log` and
`native-checks.log`.

### Reproduce the study

Use the [F590 environment](../00590-memory-reader/README.md), the
[open F325 panel](../00325-subword-suffix/README.md) and the
[F413 exclusion panel](../00413-subword-freshnames/README.md).
`SRC` defaults to `~/data/research/llm-fundamentals` and must contain
`exp_00325/001_suffix` and `exp_00413/001_freshnames`. Each supplies
`verified.json`, `setup.json`, `source.json` and `rows.json`. The
original TinyStories shards 36–41 are read from `CORPUS`. File hashes
are checked before use. Only the optional fetch needs network access.

Run serially from this experiment directory with a fresh output path.
The study core was committed before the pilot in `286d4d71`. Tag
`exp/00610` includes the finished application and verification code.

```bash
export OUT=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=0
make fetch test pilot
make run verify audit
make notebook browse SPLIT=pilot
make notebook browse
make live-pilot live-run live-verify
make live-diff SPLIT=pilot
make live-diff
make writer-pilot writer-prefix
make restore-pilot restore-run
make groups-pilot groups-run
make overlap-pilot
make --silent diagnostics >"$OUT/run/diagnostics-v2.json"
make page HTML="$OUT/pickup.html"
```

The timed writer check used `writer-run` with the campaign deadline.
`writer-prefix` reproduces the resulting 16,640 passages on a different
clock. Use just one of these targets. Without a deadline `writer-run`
continues to the full archive. The notebook is local and unencrypted.
Use a local filesystem with enough space for the saved arrays, the
reference database, working copies and replay. Keep the original
data and the system Python environment separate from the output.

For the browser checks install Playwright for Node with Chromium,
make the module available to Node, then use `make browser`. To
rebuild the [offline guide](/home/user/data/research/2027-01-01-continuous/index.html),
use `make collection PAGES="$OUT/site"` here with the original local
outputs from F603–609 available under `DATA`. This reruns the eight
CPU test and audit targets, builds seven viewers, checks the extracted
CPU command, exercises the pages and publishes the verified files.
The build uses markdown-it-py with system Python. The
interactive pages and CPU notebook work offline. Neither weights
nor the SQLite archives are in the portable bundle. From that same
checkout, `make portable-live PAGES="$OUT/site"` runs the extracted
command with the local GPU environment. It compares the stored request
and response logs for both splits. Timings are excluded.

[Study](../dev/memory_pickup.py) · [Panel](../dev/pickup_panel.py) · [Timeline](../dev/pickup_visits.py) · [Search](../dev/pickup_search.py) · [Ranking](../dev/pickup_rank.py) · [Name and city tests](../dev/pickup_questions.py) · [Scoring](../dev/pickup_scores.py) · [Audit](../dev/pickup_audit.py) · [Directory check](../dev/pickup_check_search.py) · [Diagnostics](../dev/pickup_diagnostics.py)

[Book search](../dev/reading_collection.py) · [Notes](../dev/reading_book.py) · [Stream clock](../dev/reading_timeline.py) · [Context](../dev/reading_context.py) · [Verification](../dev/reading_integrity.py) · [Command](../dev/reading_cli.py) · [Demo](../dev/reading_demo.py) · [Export](../dev/pickup_notebook.py) · [Browse checks](../dev/pickup_browse.py) · [Live requests](../dev/pickup_live.py) · [Differences](../dev/pickup_live_diff.py) · [Incremental writes](../dev/pickup_writer.py) · [Restoration](../dev/pickup_restore.py) · [Groups](../dev/pickup_groups.py) · [Viewer](../dev/pickup_page.py) · [Offline guide](../dev/continuous_overview.py) · [Release checks](../dev/continuous_release.py) · [Concurrent writes](../dev/pickup_overlap.py) · [Portable reader](../dev/pickup_portable.py)
