# F330 · Does a symbol follow new words, and does retrieval need it?

**CPU evaluation only** · [F326](../00326-subword-lexicon/README.md)
found 29.30% eight-way retrieval using the intersection of two
16-element symbol sets. One ID occurred in 86/96 instrument excerpts.
An association with a familiar word could explain both observations.
Test transfer of one ID per group to four different nouns in new stories
and intervene on the stored IDs. Use no training or closed exam.

## Freeze the readout before scoring

Use each of F326's frozen encoders, Adjacent, Initial and Rotated.
For each arm separately use all 768 intact 16-symbol addresses from
[F313](../00313-subword-filtered/README.md)'s panel saved in F326.
For each family choose the ID with highest frequency in that family
minus its frequency in the other seven. Lower ID wins ties. Keep
duplicates across families if any. These are eight **label-informed
probes** on a representation trained without the labels. Neither
the fresh data nor counterfactual responses affect these choices.

The new markers below are fixed before learning any model scores
on them. We checked availability as single subwords and rough source
counts. Each marker can already be familiar to F326's training.
Test transfer to **new probe words**, with neither the original
marker nor its plural elsewhere in a selected excerpt.

| F313 group | New words |
|---|---|
| Vehicles | bus, ship, bike, airplane |
| Clothing | jacket, sweater, scarf, shoe |
| Instruments | trumpet, flute, bell, whistle |
| Furniture | sofa, desk, bench, shelf |
| Prepared food | cookie, muffin, pie, pastry |
| Weather | thunder, lightning, breeze, cloud |
| Family | father, mother, aunt, uncle |
| Tableware | plate, cup, mug, napkin |

The labels are approximate. Bell and whistle may signal an alarm.
Report their responses separately from trumpet and flute. Do not
resample based on sense or model performance.

## Qualify the new panel

Use F235's hashes for open TinyStories sources 46–48 and exclude
canonical stories from 00–45 and 49. These shards have been scanned
earlier, including F235. Use F257's tokenizer. Apply the F309 selector
with seed 3301 and the new markers, excluding extra occurrences of
any F313 or new marker and their plurals. A 16-subword window needs a
noun at position 4 or 11 after an allowed article, adjective or other
prefix. Require 48 two-sided galleries of eight choices, a new document
and different neutralized window in every slot, no shared nontrivial
stems between sides and the same balanced order as F313. Each ordered
pair of distinct words within group appears twice in each orientation.
Scan for exact 16-ID matches to F257 training and F281 sequences,
including continuation boundaries. Remove every hit globally and rerun
selection up to eight times as in F313. No hits may remain in the
natural panel. Artificial substitutions do not have this guarantee.

Create one neutral version of each window by substituting “thing”.
In those same contexts insert each of the 32 fresh and 32 original
markers in turn. Check all 49,920 versions for exactly the intended
single coordinate, token round trip and group assignments. Edits can
violate grammar or meaning. Require the hashes, F326 outputs on all
original intact addresses and preselected IDs to be reproducible.
An oracle with a symbol per group must classify and retrieve perfectly,
drop to chance when neutralized or when these IDs are removed, and
stay perfect under removal of frequency-matched irrelevant IDs.
Check split ties, duplicate selectors and signed score differences.
Block downstream scoring on a failed prerequisite.

## Measurements

* On the natural excerpts, predict the group by checking presence
  of each of the eight selected IDs. Give ties equal credit, including
  an all-zero tie. Chance is 12.50%. Compare with the same classifier
  on neutral inputs, and with Initial and Rotated using their own
  selectors. Report natural true-group and unrelated activation rates,
  direction and family breakdowns.
* For each selected ID measure its frequency after each of the 64
  insertions and “thing” in the same 768 contexts. Compare its four
  fresh members with the 28 unrelated new words. Repeat with original
  markers as a descriptive reference. Also report classification of
  every inserted word. The controlled test weights all contexts and
  words equally. A family transfers if its natural target rate exceeds
  its natural unrelated rate and at least three of four new members
  independently raise the activation rate in matched contexts above
  **both** the unrelated new word mean and “thing”.
* Retrieve using the unchanged F326 literal intersections in the
  fresh panel. Rank all eight opposite-side candidates, splitting
  ties. Remove the selected IDs globally from both sides, without
  filling vacated places. Compare that to deleting the same number
  of distinct control IDs, matched on marginal usage over all fresh
  intact addresses without family labels. Match distinct selected
  IDs in descending frequency, lower ID first on ties. Pair each to
  the available nonselected ID nearest in count, lower ID first,
  without replacement. Report all counts. Measure individual deletion
  effects on queries in each corresponding family as a diagnostic.
  Also report retrieval after replacing both markers with “thing”.
  Repeat these interventions for Initial and Rotated.

Use [F310](../00310-subword-breadth/README.md)'s 5,000 paired gallery
bootstrap draws by orientation (seed 3101). Aggregate all versions
of one gallery before resampling. Intervals condition on this set of
nouns, selectors, deletion matches and one training seed.

## Decision

Require the Adjacent natural classification and new-word insertion
classification each to have a 95% lower bound above chance. Require
positive paired lower bounds on natural classification over neutral,
Initial and Rotated. Require at least four of eight families to transfer
by the three-of-four rule, so one family cannot drive the conclusion.

For a useful role in search require natural retrieval's lower bound
above chance, and positive paired lower bounds on intact retrieval
minus selected deletion and on control deletion minus selected
deletion. Require mean absolute mismatch of selected and control
frequencies at most two percentage points, below the 3.125% overall
mean ID usage. Larger mismatch makes that intervention inconclusive.

Success requires both transfer and retrieval. A completed miss of the
transfer conditions or an adequately matched retrieval miss is negative
for the joint test. Report narrower effects even when those conditions
fail. An unresolved comparison, timeout or replay mismatch is
inconclusive. Cap each command at 1,800 seconds and the study at
120 minutes. Replay source selection and all scores and perform a
separate CPU recount including choices, interventions and intervals.
