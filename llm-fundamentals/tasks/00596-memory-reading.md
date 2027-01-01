# F608 · Returning to an interrupted story

## Question and main comparison

Given only the next fragment from a story after a long interruption,
can one bounded memory find the right earlier passage and can a frozen
model use it? Separate exact source recovery from answering correctly
on that source. This is closer to resuming a book than the explicit
day, activity, relation and object address in F603–607. The two
possible character names are supplied to the answer reader only.
The primary comparison is one passage from a bounded lexical index
against another story’s return fragment as the lookup cue. Keep the
reader prompt fixed apart from the selected evidence. Count only
responses backed by the right earlier passage. Also require the
correct change after a single early name substitution.

## Stream

Use previously open TinyStories shards 42–45 from F413. Pin source
and index files, verify the selected canonical documents, locate the
original and stop before the next mention. Split after the first
mention at the sentence break leaving nearest to 50 words seen on
return, with at least 24 on both sides. Neither name can occur in
the return. Include two other passages for each question, each
containing only one of those names, with one occurrence. Use the
same cut preference. Sample unrelated fillers from F413's remaining
open background. Use the same sentence cut on each selected background
story if possible, skipping any without eligible cuts. Never consult full-document labels, titles or
summaries. Do not store the continuation or the question as evidence.

Separate every eighth background record (index 0 mod 8) for pilot.
Separate the first eight of each 72 F413 queries for pilot. The main
192 have 64 in each original gap band. Select two unique foils per
story in order of increasing pair frequency and then original document
order. Use independent random coins for the stored name, uniform random
order of the target and foil writes, and randomize other writes with
Python seed 6080 for the main stream and 6081 for pilot. Build the
histories twice with complementary coins to verify address invariance.
Keep all 16 eligible character strings out of cue scoring in every
condition. Verify the index receives identical lexical terms and
returns identical addresses for each question in both histories.
For each paired read use the first archive, substituting exactly that
one original source from the second copy. All distractors including
other targets must stay unchanged. Assert that the two evidence sets
are identical on misses and differ in only that name on hits. Thus
no one-name edit can affect another returned record.

Use 512 observations for the pilot and 16,384 for the main test.
Distribute the three focal passages per query across the first
quarter. Add unrelated material throughout. Issue questions after the
first quarter, half and entire stream, through the public cutoff
interface. Keep at least one unrelated passage after the focal
passages in the first quarter. Insert additional unrelated observations
after testing for restart and cutoff checks. Qwen2.5-3B-Instruct
using F590's pinned weights stays frozen on GPU 0. The prompt contains
a list of zero or more anonymous passages, the return fragment and
the two name options. Require the exact option letter A or B from
the unrestricted first token with no tie. Check both option orders.
Use an attention mask for left padding and deterministic batch grouping.
Compare logical work on every query even when prompt results are reused.

## Routing

Use a persistent ordered lexical index. Give each observation its own
timestamp. For each distinct cue term, find its frequency at the cutoff
from the last visible posting. Order present terms by increasing
frequency, then alphabetically. Read at most the latest 16 postings
per term for the first 12 terms. Default to no evidence for a cue with
no postings. Only visited postings score. Rank by the sum of
(1 + ln((cutoff + 1) / (visible frequency + 1))) squared, divided
by the square root of document vocabulary size with a floor of 16.
Break ties by most recent write. Terms are lowercase alphabetic words
at least three letters, simple plurals normalized and a fixed stop
list. Remove the 16 names before stemming. Keep distinct terms in first
appearance order. Save at most 192 terms per passage and consider at most 96
per cue. Give execution counts and storage size. Verify the database
uses bounded index searches at relevant times. The cost claim is for
fixed limits. All prompts still use dense attention.

Compare top one and inclusion in the top four. Give the model the best
four (if available) as a separate comparison. Compare the most recent
record, the correct source, no archive, and the same selector
with the next query’s return in a cycle used only for retrieval.
Latest is a guaranteed miss, a check on the scoring implementation. Include an explicit
activity hint diagnostic by assigning the right source and both foils
one shared label. Filter to those three and repeat lexical ranking.
Hand over all three separately as a control. The hint models knowing
the reading group, not inferring that group. The reader and unhinted
index cannot see these labels or names used to score answers. Never
send a numeric archive address to Qwen. Document if a supplied set
reveals the answer by counts. Include an exact name-copy baseline for
top one and a majority-of-occurrences baseline for all three. Also report an exhaustive lexical
search on all available cue terms as a reference, never as the deployed
route. Measure any shared term, a shared selected term, inclusion in the
visited list, top one and top four. Delay grows with the bank size.

## Admission and decision

Reconstruct both earlier passages and the identical cue from pinned
sources. Check name counts, foil membership, order and all gap bands.
On the actual pilot prompts require at least 22/24 pairs with the
supplied single source and at least 6/8 in each band. Require zero
complete pairs on identical masked prompts. Verify unrestricted top
scores, exact visibility and matching indexed versus direct histories
at each cutoff before and after reopening. Test future writes,
damage to the expected citation and swapping the answer option.
Stop if any check fails. Use one qualification and one main test
with replay and an independent CPU audit, 115 minutes maximum.

Evaluate all 192 pairs in the final archive. Require the exact source
among returned passages and all four answers across both name versions
and both option orders. Give answer-only performance separately.
Resample whole stories within each gap band 5,000 times, seed 6082.
Require at least half of all pairs and a positive lower endpoint
of a two-sided 95% interval against the rotated cue to consider
single-source recall usable in this setting. Prespecify the subgroup
with no shared alphabetic word of at least five letters after excluding
the 16 names, for descriptive analysis only. Separate retrieval failures from reader failures. Track
loss with longer delays. The open stories, the two-option format,
fixed split, known name set and shared reader limit generalization.
Intervals condition on a single bank and order. No training.
