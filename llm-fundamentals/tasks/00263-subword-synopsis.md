# F275 · Can we match ordinary synopses to passages without a unique name?

Build and inspect an open benchmark before any learned search.
A TinyStories record has separate `story` and `summary` fields.
Use the record identity as ground truth. A synopsis prefix might
describe a later event, several passages might fit it equally well
and a dataset summary can itself be wrong. This test measures
recovery of the source record. It cannot certify interpretation.

## Source and visible text

Use [F268](../00268-subword-holdout/README.md)'s open manifests and
data30–32. Bind the complete F146 byte streams, their source files,
the F235 and F242 manifests and F257 packed splits. Exclude canonical
documents from data00–24 and data49 including unused tails, all
F235/F242 pilot and report documents, all 528 F268 examples, and
duplicates within this collection. Keep the closed exam sealed.

Tokenize each stripped field in full with the F257 tokenizer.
The query is IDs 1–16 of the synopsis. The passage is IDs 33–96
of the story. This fixed offset skips much of the common introduction
and samples early action without optimizing the location for overlap.
Reject broken word edges and invalid byte round trips. Exclude **any
contiguous 16-ID run** in either displayed field found anywhere in
the F257 training stream. Shorter stock phrases can recur. Require
different case-folded word sequences for all visible queries and
all visible passages. Reject a query copied directly into its passage.

Require a synopsis starting with Lily, Tim, Timmy, Tom, Lucy or Max
and the same name in the passage. Reject capitalized words outside
the hero and a fixed list of ordinary sentence starters. Keep a
single hero, JSON source label and full-story length band (integer
division of token count by 128) within each episode. Displayed
lengths are identical. The name filter is a heuristic.

To reduce unsupported matches, require two distinct shared content
stems between the synopsis and passage, including one outside a
second list of generic terms. Use lowercase alphabetic words of at
least three letters, remove the hero and F268 stop list, then apply
F268's irregular forms and a simple suffix rule. Fix both word
lists and normalization in code before selection. This deliberately
favors lexical overlap. Measure its effect explicitly.

## Two disjoint tests

* **Random** draws 512 episodes of four eligible records grouped by
  source, hero and length band after reserving the hard episodes.
* **Hard** targets 128 episodes. Each contains two pairs of records.
  Within either pair, **all four** synopsis–passage intersections
  have the same set of content stems. Across the two pairs, every
  distractor has fewer matching stems than either true match.
  Thus counting shared stems scores exactly 50% in either direction
  and cannot choose within a pair. Also mark the stricter subset
  of pairs tied on exact unstemmed content words. Spelling, repeated
  words and order may still help.

Use seeded ordering (2751), greedy disjoint matching, and reserve
four extra pilot episodes per test. Shuffle queries and passages
separately. Never provide the answer map, matching pairs, original
row index, source or story metadata to a learner. Freeze 16- and
64-ID arrays separately from labels. Use four-way searches in
both directions. Also compare each hard query to only its own
passage and its matched rival, reversing the task for passage queries.
The four-way and two-way chance rates are 25% and 50%.

Report direct word Jaccard, stem intersection size, stem Jaccard,
ID overlap, training-frequency-weighted ID cosine and character
trigram Jaccard. Share a vote across ties within 1e−9 and resample
whole episodes 5,000 times with seed 2751 for the four-way and
hard two-way rates. Keep lexical diagnostics separate from future
learned rankings. A high four-way score by itself is weak evidence.

## Admission and review

Require 512 random and at least 64 hard report episodes plus the
pilots. Take up to 128 hard episodes in the fixed order. Require
complete eligibility, hash and overlap checks, deterministic rebuild
and independent CPU verification. Check identity, tied, swapped,
wrong-name and duplicate controls. Stop on any failed prerequisite,
differing verification or command longer than 30 minutes. No models
or training in this experiment.

Produce all shuffled text and a separate answer key, plus a fixed
preview of the first 12 report episodes of each test. Review the
preview before any model scoring. Note apparent ties, unsupported
synopses, stray names and surface shortcuts. Keep the frozen panel
intact. If the hard excerpts are too ambiguous, report that limitation
and seek a better test before attributing a failure to compression.
