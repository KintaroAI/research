# F328 · Do related words stay together in a larger pool?

**30 December · qualification plus non-neural reference · CPU only**

F310 and F315 used 32 words, eight alternatives per question and familiar
galleries. Before comparing new objectives, establish a new panel and measure
how much simple word co-occurrence can explain. Separate finding one related
phrase in eight from finding a cluster among all passages. The question is
whether words chosen for the same meaning tend to be neighbors after removing
the exact same word from consideration. Category names and marker IDs are
for sampling, auditing and evaluation only. Use no closed exam data.

## Independent open text

Use F257's tokenizer and F235's hashes for open TinyStories shards 33–35.
Exclude canonical documents in 00–32 and 49, which cover F257 and F313.
F235 has scanned shards for names before. Use F309's sampling rules and
F313's rejection procedure, with the following 32 new singular nouns.
The groups are human choices. Some words can have several senses.

* Wild animals · lion, monkey, tiger, elephant
* Fruit · apple, pear, banana, peach
* Plants and parts · tree, leaf, flower, bush
* Body parts · hand, foot, arm, leg
* Containers · box, bag, jar, basket
* Water · river, pond, lake, ocean
* Royalty · king, queen, prince, princess
* Toys · doll, kite, ball, puzzle

Seed 3281. A single relevant item in a window of 16 IDs, determiner or
adjective before it, position 4 or 11, no shared nontrivial stems between
opposing sides. Exclude repeats of singulars and their plurals. Use one
window per document and a distinct sequence after substituting “thing”.
Construct 48 galleries with two sides of eight, each using all groups.
For every group and orientation take each ordered distinct word pair twice.
Require all 768 windows. Reuse F309's 8-way selector with a separate module
instance so no other study's constants change.

Before scoring, exclude every exact match found by F313's scan against F257
and F281, including source-to-continuation boundaries, and rerun selection.
Permit at most eight replacements of the full panel. Stop on remaining hits
or insufficient candidates. Reopen source documents and verify spans, IDs,
positions, spelling, uniqueness, both positions, positive coverage, exclusions
and hashes. An oracle given group membership must obtain 100% on both tests,
and a constant encoder must recover the exact chance rates. Round-trip all
edits. Reject a mislabeled marker. Freeze this panel before scoring.

## Reference methods and decision

Use F315's training offsets, IDF weights and centered positive-PMI counts
with an identical fit from rotated pairs. Recount the original training
matrix and verify its hash. Include character trigram overlap. Rank each
direction by similarity. Repeat with both markers replaced by “thing”.
Use the intact word assignment for excluding same-word results in both tests.

* Compare to the eight candidates on the opposite side in the same gallery.
  Give equal probability to tied maxima. Chance is 12.5%.
* Pool the opposite **position** across all galleries. Exclude all 12
  occurrences of the exact same marker word. Of the 372 remaining candidates,
  36 belong to the query group. For each query count the fraction related
  among the ten highest scores with fractional ties across the cutoff.
  This tests a local cluster across different words and many contexts. Other
  galleries can share surface cues. No query word reaches the encoder as
  a separate field. No candidate from its own story is eligible.

For the primary eight-way comparison require Counts to exceed chance and
both its own neutral control and rotated counts with positive lower 95%
bounds. Bootstrap the original 48 galleries in orientation strata with
F310's 5,000 paired draws. Also require pooled precision above 36/372 overall
and in at least six groups, and above both neutral and rotated point estimates.
Pooled results are descriptive for a shared bank. No population claim.
Count a failed point threshold as negative and a failed interval alone as
inconclusive. Keep negative outcomes for future method comparisons.
Repeat from pinned inputs and audit pairs on CPU. Maximum 30 minutes per
stage. No changes to neural models, thresholds, words or data after scoring.
