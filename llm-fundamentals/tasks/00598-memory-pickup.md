# F610 · Rebuild context from an incoming fragment and follow the next link

## Decision

F609 reached 95/192 sources in a list of 16 and chose 94 of them
using the original passages. We want to test three consequences in a
single, larger chronological stream with different open stories.

1. Try a wider search and a supplied activity hint. Track how recall
   develops as more of the returning fragment arrives.
2. Test a cheaper shortlist. Sort 16 candidates by how well their notes
   predict the incoming text. Reopen only the top four and compare with
   rereading all 16. This focuses original reads on the likely sources.
3. Go beyond copying a name. Recover a character and use their latest
   location in the same stream. Separately let the model answer from
   a story note and two small location records in one context.

The reader is frozen Qwen2.5-3B-Instruct at the F590 revision on GPU 0.
Open data only. No fine tuning. The purpose of the cue is to support
returning to a project when its name is known. The identity is supplied
by the environment, never inferred from a hidden correct address.

## Chronology and interventions

Use all 408 earlier F325 name queries, open shards 36–41. Their stories
and templates must be disjoint from the F413 panel used in F608–609.
Pilot the first eight of each 136. Score the other 384 (128 per gap
band). Follow the F608 sentence cut with a return close to 50 words and
two named foils per source. Stop before any second mention. Test name
edits one source at a time, holding other named stories fixed. Use the
first 4,096 eligible background stories in data36 for pilot and next
65,536 for main. Require distinct canonical documents and valid cuts,
excluding all F325 and F413 document hashes, including nested filler
records. Use F608's foil procedure. Use Python seed 6101 for pilot and
6100 for main. Record ties, document order and assignments in the
implementation before running. Use a single chronological index with
immutable original observations. One active prompt per call. A probe
never becomes an observation.

The main archive grows from 16,384 passages to 65,536. Balance 256
opaque book labels, with 64 passages per book at the first checkpoint
and 256 at the last. For the pilot use eight labels and 512 then
2,048 passages. Assign the target stories evenly, sharing a label
with their two foils. Shuffle all first-window writes including the
targets. Interleave labels throughout. Complete each book with
unrelated material through the final cutoff. An exact hint supplies
eight bits in the main case. A wrong hint points to the next book in
a fixed cycle. No explicit title, collection, question ID, original
age or answer choice enters the global search.

The archive also has a small typed directory of visits. Each of the
16 people has one earlier city and a later update recorded between
the two reading checkpoints. Use distinct cities within each pair and
no overlap with that pair's old cities. Preserve the old version.
Reverse both current assignments of the queried pair as a second
intervention. Every other person's location and every earlier visit
stay fixed. Visit IDs and passage IDs must have unambiguous positions
in the shared chronology. Only stories take part in the story search.
Name alternatives are made available to the answer stage, after the
address is chosen. Actual location reads must use the requested cutoff.
Use a stale address or a wrong activity as damage controls.

## Address selection

Keep F609's exact writer, masks, posting budget and frozen likelihood
procedure. Generate one view for ranking with all 16 names replaced by
Alex and another for answering with names retained. Exact unmodified
passages stay available. No writing with future text. Every prefix
search depends only on the cue words seen so far, before the eventual
question. The writer never gets these words. Test the full fragment at
the early checkpoint. At the final checkpoint, test the first eight,
first 24 and all returning words. Each prefix is scored independently.
Allow the decision to change. Keep the two known eight-word cues
with no lexical terms in the denominator.

Compare these addresses, counting every miss.

* Global. Use F609's spaced single and pair route. Keep 16. Also score
  up to 64 at the full final return. Reuse identical model contexts
  where possible and charge the wider policy its full logical cost.
* With book hint. Score up to the 256 latest visible passages for the
  given label by the same all-term score and global prefix counts.
  Keep 16, including most recent as the tie breaker even with zero
  shared terms. Measure recency alone and the wrong label as controls.
  This is an explicit, bounded collection. A larger collection could
  lose old passages again at the 256-row cap. This changes both the
  information and the search algorithm. The clean comparison of notes
  uses the same hinted top 16 throughout, comparing reopening four by
  note scores with reopening four by lexical scores.

For each actual list report first by lexical score, first by note
likelihood, first by original likelihood, and first by original
likelihood among the two or four best notes. Also give original
ranking among the first four lexical entries. Charge exact token
positions for both stages. Hold candidate IDs fixed across changing
what goes into the ranking and changing names. No visit or name
option may affect ranking. Compare visible source recovery at 8,
24 and all words. Report switches, fixes and regressions for the
four-reopen method. A switch on an ambiguous partial cue is allowed.
Report source stability between early and late checkpoints separately.

## Meaning and updates

At the final full return, answer the two spelling alternatives from
the selected original in both option orders as in F608. Require
agreement and physical evidence before following the predicted name
to its latest visit. Test both schedules. Give the resulting city
and exact source and visit stamps. Strict success requires both names,
both option orders and both schedule assignments, the right passage
and the right current visit each time. Disagreement or missing evidence
is a decline. These are scripted query types and the visit is a typed
observation, so include a name-count lookup with the same candidate
choices and a supplied-source control. Evaluate the old cutoff as
well as changing current visits. Charge missed cases. For a stale
control ask the current question of the earlier visit.

Separately, with the same selected source, show the frozen model its
unmasked note and the two corresponding current visit records. No
raw passage. Ask which city the mentioned character is now visiting.
Reverse the two visit lines, swap the current cities and test both
name versions independently. Score the unrestricted first token.
Require the true source, the correct name in the presented view,
the correct city under all eight changes and the right visit version.
Compare source text, the short note and a short note carrying the
explicit list of detected names from the fixed vocabulary.
Also give these views at the supplied source. Compare reading the
name then a deterministic visit lookup with giving both visit records
directly. Record the difference between literal source facts,
model answers, and supported ones. This tests a narrow two-fact join.
The linked decision and the direct answer have different inputs
and costs. A copied name followed by an exact key is a strong control.

## Gates and stopping

Require all source identities, early and late cutoffs, label counts,
single edits, name-independent views and visit versions to pass
a direct CPU check. Verify token scoring, candidate and pair
budgets, timestamps, rejection of stale evidence, and real order
changes. Every correct name must give the right earlier and revised
visit. Require the original single-source name prompt to solve
at least 22/24 pilot pairs with at least six per band. Require zero
complete pairs on wrong-label or stale paths. Test the direct city
readout separately on supplied single names with both city orders,
requiring at least 22/24 pairs across name and current schedule swaps, with a minimum
of six per band. Corrupt each individual stamp and check that a lucky
guess cannot pass. Count individual answer-only hits on damaged paths.
No tuning of prompts on main.
Preflight the time estimate with the real workload before admission.
Stop for a broken prerequisite and preserve any failed attempts.

The primary policy uses the known book, short notes and reopening
four originals before reading a name and following the visit. Require
at least 75% strict final joint success on 384 questions and a
positive lower 95% paired difference over the same procedure without
a hint. The secondary efficiency target is retaining 95% of the
full-16 original ranking's exact source hits while spending less than
75% of its model input positions in ranking. Retention is the intersection
of correct-source decisions divided by all correct full-16 decisions
on the final complete return with the supplied book. Count gains and
losses, past and separator tokens, every scored suffix and all misses. Charge writing and index
costs separately. Report the estimate with and without amortization.
For the direct two-record use of notes, require 90% of the corresponding
supplied full-text wins on notes alone before claiming they can replace
the original. Use paired resampling of complete stories, stratified by
original gap band, 5,000 draws with seed 6102. Intervals condition on
one bank and one order. Other comparisons are diagnostics. Verify on
CPU and replay on the one GPU. End all study work by 08:00 Chicago.

## Final implementation details fixed before the pilot

* Allocate labels to F325 rows in order modulo the label count. Give
  each source two unique foils before shuffling. Use the same seed
  for base spelling coins, shuffling the unused filler pool, the first
  window, then the last window. Foil selection follows F608. Use an
  independent seed 6103 for pilot visits and 6104 for main. Visit
  values are single Qwen tokens from F603 cities. Use two different
  cities for each pair at each checkpoint. Order the initial 16 visits
  before the first passage and insert the 16 updates between the first
  and second windows. The ordered timeline maps observations to their
  passage numbers or visit keys. No schedule change affects the
  candidate search.
* The global 64 comparison reuses the top 16 of that same lexical
  ranking for the regular final test. Short lists stay short.
  Within each 16 compare the four note selections with a control that
  rereads the longest initial lexical prefix fitting the **same**
  total input positions, including observed return words for every
  candidate. Use zero if the first passage does not fit. This
  diagnostic uses cached scores of the actual originals. It does
  not reuse token positions when charging the methods. Keep the
  lexically first four as a separate control. No exact wall-clock
  equivalence is implied. Reopening a set means select its best
  original likelihood, breaking exact ties by original lexical rank.
* At each cue measure source recovery. Answer after the full fragment.
  At the first checkpoint use the supplied source, global notes with
  four reopens and hinted notes with four reopens. At the second
  checkpoint include these and their full-16 controls, global-64
  full and four-reopen, the wrong book, and the most recent passage
  of the correct book. The wrong book uses the lexical winner from
  the next book. Count individual results, then strict answers.
  For the supplied and hinted four-reopen addresses at the final
  checkpoint, run the direct two-record city prompt. Ask even if
  the chosen source is wrong. Record both literal joining and direct
  questions. A positive claim about the fraction of direct wins
  retained on short notes also requires at least 75% of all supplied
  full-text direct city panels correct. Below that, call the direct
  comparison inconclusive for substituting notes. Reject response
  ties and require a single-token city. Supply all 16 single-name
  fixtures in the pilot even if some name pairs are rare.
* Use matched story and band resampling for the primary outcome,
  the same-list cost control and all-16 retention. Keep the correct
  book supplied only for those comparisons. Other diagnostics do
  not select the winning method after seeing results.
* Allow one pilot, one main comparison and its replay, up to 390
  minutes in total, with the 08:00 Chicago stop overriding. Price
  each stage from the real pilot. Scale by distinct observations
  for the writer and actual candidate, suffix and answer work for
  the remaining calls. Include CPU, repeat and verification reserves.

The first checkpoint has only the original visits. Keep them fixed,
including on the stale control. Intervene on the new visits at the
last checkpoint only. Add a list-alone diagnostic to the direct
question. It uses the same deterministic list as the note with names.
