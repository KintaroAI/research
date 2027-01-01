# F609 · Let a short memory compete to explain the returning fragment

## Question

A reader must select a source before answering about it. Can the
same frozen model that writes a short note select an older one by
how well it predicts the returning words? Can it answer from this
note without seeing the original? This trial is about a complete
route, with controls to locate any gain or loss. F608's 192 open
stories are development data. No claims about generalization to
unseen books. No training, same GPU 0 and pinned F590 weights.

## Leave the reader out of candidate generation

Reuse the final F608 archive, targets, foils, cutoffs and exclusions.
Compare candidate routes on the 512 observation pilot and 16,384
observation main stream at their final cuts. Never read future
frequencies. Use only returned text for search. Neither name option,
label, question number, known delay nor source address enters the
ranking. Mask the fixed 16 names in every ranking view before any
neural work. Require identical candidate orders for each spelling.
Use the single-source overlay from F608. No selection or prompting
using the test answers. Queries are read-only.

Start from 12 rare terms and the original posting count B for each
request. Compare five routes. Preserve F608. Give its same nominees
a score using all shared terms. Then sample up to 16 evenly spaced
postings per selected term across time. Next use a mixture as in F571. Keep posting visits equal to B.
For each document index all unordered pairs in the last 24 unique
terms in order of first appearance. Ask for all pairs of the 12
selected query terms. Spend at most floor(B/2) visits on nonempty
pairs in increasing visible frequency, up to 16 per pair. Spend any
remainder on the ranked single terms, from rarest first. Within lists
choose the midpoints of equal population intervals. Fetch postings
by indexed ordinal. Control by spending that same split on the
newest postings. Charge frequency and pair probes separately, also
the costs of constructing the second index. This matches posting
visits. Other costs can differ. For all four rescored variants rank the union
by F608's all-term score. Keep at most 16 sources. Compare with the
original exhaustive all-term reference. Record the fraction that
arrive in candidate sets and at ranks one, four and sixteen. Include
the low overlap subgroup.

## Judge the shortlist on what actually followed

Use the stratified single and pair mixture regardless of pilot
quality. All ranking views hide the 16 eligible names with one
constant replacement, Alex (case insensitive whole words). For each candidate ask how well it predicts the
observed return from the story. Compute the mean teacher-forced log
probability of the actual current fragment under the frozen model,
using the same exact suffix tokens, no chat wrapper and no loss on
the candidate. Tokenize the candidate, two newlines and return
separately. Score the first return token too. Prefer earlier lexical
rank on exact ties. A reader never sees the substituted names when
answering. Provide the passage itself, a generated note, or its
first and last tokens joined using the same number of positions as the
note (capped at the source length, extra token at the front if odd,
no inserted marker). Hold all candidate IDs and tie ordering fixed. Include a
deliberately broken association by cyclically rotating note scores
within each list. Never use any tokens beyond the current fragment.
Test the same reader on both name orders and both single edits,
requiring the right source, as in F608. For this one-source test the
exact-copy control also gives the most optimistic reader score when
the right source is chosen.

Create an English note at write time for each document in each
view with a greedy frozen model. Up to 40 output tokens. The summary
prompt asks for a single short sentence retaining names and the
main event. A masked note ranks the candidate. A second independent
note written from unmasked text is the payload for answering. Generate
an additional note for the complementary version of each eligible
source for paired evaluation only. No writer sees the cue or options.
No existing note gets overwritten. Save exact provenance, clipping
and size. Neither a title nor a summary from the dataset is allowed.
Reusing identical prompts across versions and methods is permitted.
Account for both notes, index, exact text and reranking work.

## Locate the loss

Compare single-source answers after searching with F608, the improved
lexical mixture and likelihood on full text, notes or equal-budget
extracts. For the note route, answer using the generated note itself,
a length-matched extract or the original passage at the same address.
Test the same three views at the supplied address to measure note
quality independently. Use a deterministic exact spelling count and
both answer orders. Measure missing, invented or changed names, and
check when the model can answer without the right support. A compact
answer requires the relevant version's name in its text, the right
address and the correct first token in both orders for both versions.
Answer-only wins with missing support are reported separately. A name
question does not demonstrate general reasoning over the summary.

## Stop and evaluate

Before main, verify pilot source digests, SQLite plans and ordered
postings against a direct implementation, exact posting budgets and
ranking independence. Test suffix tokenization against a manual
next-token loss. Require identical name-masked views across edits,
deterministic note decoding, correct rejection of damaged evidence,
the original answer prompt on the right passages (at least 22/24
and six per gap band), and an empty view with no paired wins.
Measure throughput before committing to main. Stop at an invalid
setup or if projected main and replay exceed the time budget.
One disjoint pilot, one main and a repeat, GPU 0 only.
Allow up to 205 minutes. Keep all outputs, including stopped runs.

Primary endpoint is complete, supported answers from notes after
likelihood ranking with notes, compared to F608 and to lexical mixture
with reopened sources. Require at least 48/192 complete answers
and strictly positive lower bounds versus both to recommend that
path. Resample whole stories 5,000 times within the three bands at
seed 6092, 95% paired intervals. Require at least 90% of the
supplied-source full-text wins to survive on supplied notes for a
compression claim. Report diagnostic ranking, source, note, reader
and copy controls even if the end-to-end hypothesis fails. Every
stage has a fixed budget independent of archive length. Time and
space comparisons must include the neural writer and reader.
