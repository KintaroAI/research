# F608 · Returning to an interrupted story

[Plan](../tasks/00596-memory-reading.md) · [Checks](../tasks/00596-memory-reading.json) · [Try the notebook](../../CONTINUOUS_MEMORY.md#search-a-notebook-locally) · [Offline explorer](/home/user/data/research/2027-01-01-continuous/reading.html)

**When given the right opening the frozen reader recovered all 192
stories. With search over 16,384 passages it recovered six.** A
supplied activity label narrowing the search to three passages
brought that to 172. Giving all three to Qwen at once recovered
only 72. The unhinted search missed the 96-story target.

## What the reader sees

Imagine reading a story, doing something else for a while, then
encountering another paragraph. Can you find the opening and name a
character who appeared there? We used the 192 main stories from the
open [F413](../00413-subword-freshnames/README.md) study. Split
the text at a sentence boundary leaving about 50 words before the
second mention of a particular name. Stop before that mention. The
first part contains that name once. The returning fragment contains
neither name option. The archive sees just the first part. No author
labels, metadata summaries or future prose are indexed.

Write a passage once. The 192 openings and two distinct foils per
opening are interleaved with other stories in the first 4,095
writes. One foil mentions each candidate name once. Filler stories
are cut before their endings too. Ask about all 192 stories after
4,096, 8,192 and 16,384 writes. Time away and number of competitors
increase together. Each return is a read-only probe. The reader has
one context and never appends its answer to the observations.

A fair pair of questions needs every distractor fixed. Eighty-two
of the 192 stories compare Lily with Lucy. Changing every name at
once would also change some competing passages. Instead each read
replaces exactly the one intended observation, preserving all other
records. The opposite spelling is taken from a separate validation
copy. Both indexes exclude the 16 possible names before matching.
Every cue routes identically in the two indexes. The actual reader
sees only the returned passages, returning paragraph and two possible
names. The search never sees the options. The supplied-source and
activity-hint controls do get extra information.

## Where the source goes missing

The notebook records a cumulative count alongside every word
occurrence in its list of distinct observations. This gives the
frequency as of a particular time with one indexed lookup. Select
up to 12 rare words from the fragment. Read at most 16 latest
postings per word at that time. Score only the observed matches
using squared inverse document frequency with length normalization.
See the plan for exact weights. The reference ranks all passages
sharing indexed words with the cue. It is an expensive diagnostic.

| Observations | Any shared term | Selected term matches | Reached source | Top four | First | All terms, full scan first | With group hint first |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 186 | 175 | 148 | 74 | 41 | 51 | 173 |
| 8,192 | 186 | 174 | 96 | 33 | 18 | 44 | 172 |
| 16,384 | 186 | 174 | 48 | 16 | 6 | 43 | 172 |

At the last cutoff, six stories shared no indexed word. Twelve more
had none among the selected words. Another 126 shared a selected
word, but for every such word 16 newer records crowded out the old
passage. Of 48 stories searched, 42 lost the first rank. Sorting all
passages by the reference rule also missed 149 first places. The
hint is a supplied label shared by the source and the two named
foils. Search within that group uses the same selected words with
their original global frequencies. It can decline if none match.
This is a substantial advantage. The model did not discover that
group from the fragment.

## Checks

The 24 pilot stories are the first eight in each F413 gap band.
All 24 passed when given the correct single passage. Both versions
in both answer orders worked. The empty archive got zero full
pairs. A name count solved all 24 on the supplied three passages.
On 512 observations bounded top one got nine pairs and top four
got 14. No changes to the prompts or route after the pilot.
No background story or question in the pilot occurs in the main
bank. Background comes from open shards 42–43 and target stories
from 43–45. Seed 6081 for pilot and 6080 for main.

The frozen reader was Qwen2.5-3B-Instruct at F590's pinned revision
on GPU 0. At the end of each prompt keep both top logits.
A tie or an output other than the correct letter fails. Identical
prompts reuse the exact same output. The model gets no extra role
labels, timestamps or history between calls. This is a controlled
test of locating and reading a passage, with the question time,
boundaries, spelling alternatives and omission of all 16 names
from search provided by the design.

## Answers with the right source

All four decisions must be correct, switching between names as
the earlier text changes and remaining correct as the order of
the two options changes. Count ties and other words as failures.
Scores are complete stories out of 192. “Copy” uses the more frequent
of the two names among the passages, declining ties. The reader
receives no citations. We check that the source is among its inputs.
An individual correct option letter on a miss cannot complete the
paired test because the two inputs are then identical.

| What the reader sees | 4,096 | 8,192 | 16,384 | Copy at 16,384 | Single decisions /768 at 16,384 |
|---|---:|---:|---:|---:|---:|
| Top one | 41 | 18 | 6 | 6 | 365 |
| Top four | 55 | 23 | 12 | 7 | 409 |
| Search inside the three-passage group | 173 | 172 | 172 | 172 | 728 |
| All three in that group | 72 | 72 | 72 | 192 | 582 |
| Supplied opening | 192 | 192 | 192 | 192 | 768 |
| Another story's cue for search | 0 | 0 | 0 | 0 | 305 |
| Latest | 0 | 0 | 0 | 0 | 367 |
| No memory | 0 | 0 | 0 | 0 | 379 |

* Switching the lookup to the next story's cue keeps the reader's
  own fragment unchanged. The gain of one-source search at the
  last cutoff was 3.13 percentage points, interval 1.04 to 5.73
  (95%, 5,000 paired resamples of stories within original gap bands,
  seed 6082). A small positive gain on this fixed bank. The latest
  record is guaranteed unrelated by construction.
* Top four contained the right passage 16 times at the last cutoff.
  The reader succeeded on 6/6 first places, 3/5 seconds, 2/3 thirds
  and 1/2 fourths. Supplying the whole activity group gives a shortcut.
  Each foil has a different name, so the target always gives its own
  name a majority. This explains the perfect counting rule.
* The hint selected the right passage 172 times, a wrong one three
  times and no passage 17 times. The reader and name lookup both
  answered every correctly selected single passage. This task is very
  good for locating where a route fails. It has limited value for
  testing reasoning beyond copying.
* Among the 20 returns sharing no alphabetic word of five or more
  letters after name removal, top one, four and hinted search solved
  zero, one and ten. This subgroup is descriptive. In the original
  near, middle and far bands of 64 each, unhinted one solved 1, 3,
  2 and hinted search solved 51, 62, 59. F413's original gap lengths
  describe the story text, not the length of the appended interruption.

## Cost and limits

The main SQLite archive occupied 17,850,368 bytes for 16,384 original
passages and 461,523 postings. Building it on a local disk in three
transactions, including the live lookup checks, took 3.50 s on one
run. At the last cutoff 192 ordinary lookups made 3,420 term-frequency
probes and read 35,440 postings for 32,318 distinct candidates counted
within each request. Each lookup uses at most 96 frequency probes and
192 posting rows with at most four source passages for the reader.
SQLite used indexed searches at each cutoff. With bounded terms, text
and read limits this is O(log N) work per request and per insertion
and O(N) storage. The exhaustive reference, full integrity audit and
replays are outside those deployment bounds. No attention kernel changed.

The main test requested 18,432 prompt evaluations. Identical prompts
reduced that to 6,496 forwards on individual examples, batched in
363 groups with left padding, 2,140,892 input tokens before padding,
2,147,866 after. The longest was 1,583. Reader time 224.35 s,
peak allocation 6.84 GB, main wall time after load 271.22 s.
At the final cutoff the 768 logical questions took 179,080 prompt
tokens for one passage versus 438,828 for four. The larger archive
still contains every old source. They became inaccessible to this
shortlist. Try sampling posting ages and giving less common word
pairs a share of the same budget before expanding the reader.

## Reproduction

[Notebook](../dev/reading_index.py) · [CLI](../dev/reading_cli.py) · [Open source reconstruction](../dev/reading_panel.py) · [Routes](../dev/reading_routes.py) · [Question pairing](../dev/reading_cases.py) · [Driver](../dev/memory_reading.py) · [Frozen reader](../dev/reading_gpu.py) · [Scores](../dev/reading_scores.py) · [CPU audit](../dev/reading_audit.py) · [Viewer](../dev/reading_page.py) · [Local results](/home/user/data/research/llm-fundamentals/exp_00608/001_reading/)

Use the F413 source manifest and original rows in `SRC`, open
TinyStories shards 42–45 in `CORPUS`, and the F590 environment.
The notebook itself needs only Python and SQLite. From this
experiment directory with the original data in place, run the
following with a fresh output directory. The data builder pins
source, row and shard digests. Notebook code at `baf1ffc1`,
reader at `f9b2ef30`.

```bash
export OUT=$(mktemp -d)
make fetch test pilot
make run verify audit
make page HTML="$OUT/reading.html"
```

The independent CPU audit reconstructed both histories, their
postings, exact searches, prompt hashes and scores. It rejected
13 deliberate corruptions per split. Eleven tests included complete
CLI restarts, failed transactions, cutoff reads and query plans.

The offline explorer opens at story 39. At 4,096 passages, the
source ranks first. By 16,384, “surf” occurs in 19 records, with
this source 17th newest. Raising the display cutoff by itself
does not recover it. Changing to the group hint does. Browser checks
reproduced all 18,432 displayed prompts and both name readings at
each cutoff. Layout checks covered 320 to 1,366 pixels.

The GPU replay reproduced all six checked files per split byte for
byte, including original passages, prompts' hashes and every first
token. Code and report at `exp/00608`.
