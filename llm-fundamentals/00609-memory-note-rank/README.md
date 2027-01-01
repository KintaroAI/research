# F609 · Choose a memory by predicting the return

[Plan](../tasks/00597-memory-note-rank.md) · [Admission checks](../tasks/00597-memory-note-rank.json) · [Compare the notes](/home/user/data/research/2027-01-01-continuous/notes.html)

**The note-only path solved 63 of 192 interrupted stories, up from
six with the original search and 42 with the improved lexical search.**
Using the notes to choose a source, then reopening it, solved 75.
Ranking the original passages solved 94. Of 95 stories that made it
onto the shortlist, that last method missed just one. The main
remaining loss was finding the right set of candidates.

## Which earlier memory makes the new text least surprising?

[F608](../00608-memory-reading/README.md) reached only 48 of 192
earlier passages after 16,384 observations. Six won and all six
answered correctly. The source remained on disk even when a more
recent passage had displaced it in search. We kept the same cases
and frozen Qwen2.5-3B-Instruct reader. These are open development
stories. There is no extra activity hint.

First try to include the source among 16 candidates. Then let memories
compete to predict the observed returning paragraph. For each candidate
sum the negative log probabilities assigned to the actual return tokens
and divide by the number of return tokens. Lower wins. The competition
ends before the first token we want to ask about. The two name options
are first shown to the answer reader, after the decision. Ties in
mean loss keep the earlier lexical rank. The controls compare a
generated note, the original, an extract taking the beginning and
end up to the same number of tokens as the note, and note scores
shifted by one within each shortlist.

All eligible names become “Alex” for ranking. In passages with more
than one person this can hide distinctions. Generate the ranking
note **after** substitution, so a model that omitted the name or
used a pronoun cannot leak which name was present. A second note from
the natural text is what the answer reader sees. The archive keeps the
originals in case we decide to look again. The writer gets exactly one
passage per context, before opening any question. Greedy generation
requests one sentence retaining names and the main event, up to 40 tokens.
Identical inputs reuse the same note. We also generate the 192
alternative names' versions for scoring, hidden from the selector.

## Search a bounded number of old postings

For every cue, match F608's number of visited posting rows. All variants
use its term exclusions, truncation, normalization and tie breaking.
The comparison isolates two kinds of loss.

* **Scoring.** F608 scored only the particular postings visited.
  Rescore the very same candidates using every matching query term,
  still bounded at 96 query terms and 192 document terms.
* **Which records to visit.** For each selected term, use the midpoints
  of equal population intervals across its visible occurrences. This
  spreads the reads through history. A second index on occurrence
  number permits direct seeks without skipping past long posting lists.
  For a separate comparison allocate up to half the original budget to
  unordered word pairs as in [F571](../00571-recsa-pairclue/README.md).
  Write all pairs among the final 24 distinct terms in first-appearance
  order. Search pairs among the 12 selected terms in order of increasing
  visible frequency, spending at most 16 visits per pair. Spend the
  remaining visits on single terms starting with the rarest. Test
  both newest and spaced selection. Use spaced with pairs for every
  neural ranking, regardless of the pilot outcomes.

Additional frequency probes, word-pair writes and scoring all the
terms of every nominee cost extra. The CPU does access passage text
to compute lexical scores. “Note only” describes the neural ranker
and reader inputs. The deployment index has fixed per-passage,
per-query and candidate limits. With those limits, the directory
work is O(log N) per operation, O(N) space. This does not speed up
dense attention in the model.

## Qualification

The first pilot stopped before scoring the questions. Two ways of
computing the 151,936-way token loss exceeded the tolerance on 6/48
positions of the first suffix. Recomputing in double precision showed
a maximum error of 0.00003412 for the original strided PyTorch
reduction. Keeping the vocabulary contiguous brought that down to
0.00000076, below the unchanged tolerance. The same 860 pilot notes,
index references and SQLite file reproduced exactly. Both the stopped
pilot and the corrected one are retained. Source `24b5cb43`,
numerical correction `fe32e487`. Sampling flags in the saved model's
generation defaults were ignored in greedy mode.

The corrected 24-story pilot passed. It scored all 24 with the source
supplied, none with empty memory and 18 with the right note supplied.
At the 512-passage cutoff the first lexical result solved 13, ranking
with notes and answering from the winning note solved 15, reopening
that passage solved 20 and ranking with all 16 original passages
solved 22. The CPU audit checked 117,154 pair postings and 1,152
likelihoods. The preflight scaled measured throughput by archive size,
added a 75% margin to inference and allowed six minutes of CPU work
per pass. The 76-minute estimate included a replay.

## Which memories survived the search?

Numbers out of 192. “Reached” counts a source among all distinct
nominees, before ranking. All five bounded searches visit 35,440
postings in total. The full reference has no such limit.

| Search | Reached | First 16 | First 4 | First |
|---|---:|---:|---:|---:|
| F608 newest | 48 | 26 | 16 | 6 |
| Newest, rescore all terms | 48 | 43 | 32 | 26 |
| Spaced singles | 110 | 94 | 67 | 42 |
| Newest and pairs | 104 | 83 | 61 | 42 |
| Spaced singles and pairs | 126 | 95 | 63 | 42 |
| Full lexical reference | 186 | 100 | 65 | 43 |

The first row's 26 comes from the independent audit. F608 originally
saved only four hits. Its inherited `newest.sixteen` counter in
`scores.json` is limited to those four. The audit reconstructed all
ranks from the original postings and checked the first four exactly.
The two spaced lists shared 82 correct sources among their top 16.
The pair directory added just one net hit at that cutoff, gained 13
stories and lost 12. We have no clear reason to pay for its storage
for one additional hit.

In the pair mixture, 16,985 visits went to pairs. The search added
12,639 frequency probes to 3,420 single probes, used indexed ordinals
and rescored 29,477 distinct nominees summed across questions. The
SQLite file with both extra indexes grew from 17.85 MB to 210.98 MB,
including 3,938,074 pair entries. Local construction and integrity
checks took 31.94 s. The note text and audit files are separate.
For a CPU notebook, try spaced single words before assuming pairs
will help. The present implementation builds both directories to
enable that option.

## Does a short note point to the right passage?

Freeze every list of 16 from spaced singles and pairs. The following
rows use **the identical lists**. Only how we rank them changes.
The first- and second-place comparison tells us how many original
passages a future reader might want to reopen. It does not measure
that policy yet.

| Evidence used for ranking | First | First two | First four | First on 20 low-overlap stories |
|---|---:|---:|---:|---:|
| Lexical score | 42 | 50 | 63 | 0 |
| Equal-length extract | 51 | 65 | 82 | 2 |
| Generated note | 75 | 87 | 91 | 3 |
| Rotated note scores | 2 | 11 | 20 | 1 |
| Original text | 94 | 95 | 95 | 4 |

The rotation still uses the true losses but assigns each to the
neighboring candidate. The particularly difficult subgroup has no
shared alphabetic word of five or more letters after excluding all
names. Its results are descriptive. A score can use continuity of
wording, style, grammar and punctuation. This test cannot attribute
its success specifically to semantic understanding.

## Can the answer reader use the notes themselves?

Every success requires the right original source, each version's
name present in the reading view, and the correct unrestricted
answer token in both orders for both versions. Ties fail. The
counterfactual changes just the actual source. Every distractor and
the return fragment stay fixed. The supplied-source controls show
the maximum performance for each view with this reader.

| Address decision | Reader input | Right source | Complete | Name-count control |
|---|---|---:|---:|---:|
| Supplied | Original | 192 | 192 | 192 |
| Supplied | Note | 192 | 166 | 166 |
| Supplied | Extract | 192 | 144 | 144 |
| Lexical mixture | Original | 42 | 42 | 42 |
| Rank by extract | Original | 51 | 51 | 51 |
| Rank by note | Note | 75 | 63 | 63 |
| Rank by note | Extract | 75 | 61 | 61 |
| Rank by note | Original | 75 | 75 | 75 |
| Rank by original | Original | 94 | 94 | 94 |
| Rotate note scores | Original | 2 | 2 | 2 |
| No memory | Empty | 0 | 0 | 0 |

* The main criterion passed. The 63 answers exceeded 48. Versus
  F608, the gain was 29.69 percentage points [22.92, 36.46]. The
  gain over the new lexical mixture was 10.94 points [3.13, 18.75].
  Reopening the winner after ranking by notes gained 17.19 points
  [10.42, 24.48] over that mixture. Ranking original passages gained
  27.08 points [20.83, 33.33]. These 95% intervals use 5,000 paired
  resamples within the three original gap bands at seed 6092.
* The compression criterion failed. The 166 retained supplied answers
  are 86.46%, below 90%. On those 384 source versions, 51 notes
  omitted the name and none introduced its paired alternative. Notes
  beat length-matched extracts by 11.46 points [5.73, 17.71] when
  given the right source. After selection the difference was just
  two pairs. Four notes generated from masked text included one of
  the 16 eligible names. None occurred among the ranked notes.
* With the right address and the right name visible, a literal name
  count matched the reader. No unsupported answer produced a complete
  win even before requiring evidence. The contribution from prediction
  is strongest **in ranking the memories**. Answers here still test
  name retrieval. They do not show reasoning over several summaries,
  autonomous learning of private symbols or long-term weight stability.

## Work and reproduction

The writer produced 26,235 distinct notes across the two views and
paired edits using 4,340,114 input tokens and 399,407 generated tokens
including end markers. Average note length 14.22 tokens excluding
end markers. None hit the 40-token cap. In the ranking comparison
3,072 candidate contexts used 396,769 original tokens, versus 43,387
for each short view. The returning words must still be scored in
each view. The 9,216 likelihood evaluations together used 1,038,039
inputs. The final answer comparison used 4,518 distinct prompts and
889,288 tokens after reusing identical prompts. Note-only answers
took 108,202 input positions before reuse versus 197,208 reopening
the same winners. This excludes the writer and ranker.

One RTX 3090. Main wall time after load 1,039.32 s, including 723.14 s
generating notes, 122.18 s scoring suffixes, 94.00 s answering and
the CPU work. Peak allocated GPU memory 8.89 GB. Shorter scoring
contexts alone do not establish an end-to-end speed advantage.
The setup is a batched chronological simulation. The user-facing
notebook below also supports incremental inserts and restart.

[Incremental notebook](../dev/reading_book.py) · [Model integration](../dev/reading_assist.py) · [CLI](../dev/reading_cli.py) · [Directory](../dev/reading_clues.py) · [Checks](../dev/reading_clue_check.py) · [Writer](../dev/reading_notes.py) · [Likelihood](../dev/reading_likelihood.py) · [Search](../dev/reading_note_cases.py) · [Views](../dev/reading_note_views.py) · [Study](../dev/memory_note_rank.py) · [Scoring](../dev/reading_note_scores.py) · [Audit](../dev/reading_note_audit.py) · [Explorer](../dev/reading_note_page.py) · [Results](/home/user/data/research/llm-fundamentals/exp_00609/001_notes/)

Use F608's two verified splits under `SRC` and the F590 environment.
From this experiment directory run the following with a fresh output
path. The study pins the source files and weights. The independent
CPU audit takes generated IDs, NLLs and highest logits as measurements.
It reconstructs token widths, candidate lists, name substitutions,
mean losses, rankings and decisions. The separate GPU replay tests the
measurements themselves.

```bash
export OUT=$(mktemp -d)
make fetch test pilot
make run verify audit
make page HTML="$OUT/notes.html"
```

Both pilot and main replayed on the same GPU. Each of the seven
saved files per split matched byte for byte. The CPU audit and
19 unit tests passed. The offline viewer reproduced 9,216 prompt
references and answers, 3,072 candidate contexts and 12,288 ranking
rows across the 192 cases. Controls and layout were checked in
Chromium at seven widths from 320 to 1,366 pixels. In the separate
CLI example the note and original both answered Lily. Appending a
fourth observation added one note. After restarting, requesting the
old cutoff returned the identical answer, passage, note and loss.
See `notebook.log`, `run-verify.log` and `audit.log` in the results.
