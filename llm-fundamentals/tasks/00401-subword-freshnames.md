# F413 · Confirm the longer fallback on different stories

[F407](../00407-subword-fallback/README.md) won 163 of 384 edit
pairs when the retrieved prediction kept its original context
and the fallback used the latest 160 subwords. The same pairs
had been used to design this rule. Test the frozen rule once on
different documents with a different background bank.

## Lock the examples before scoring

Use the [F325](../00325-subword-suffix/README.md) name criteria,
eight spelling pairs and F257 tokenizer. Sample only unused
documents in the previously open TinyStories shards 42–45.
F325 reported 92 eligible far candidates in these shards before
further exclusions. Use F325's original canonical hash scan of
00–35 and 49 solely for exclusion. Remove prior F228/F235/F242
name documents and templates and all F325 selected documents,
fillers and templates. Exclude F348, F358, F363 and F400/F404
bank documents. Exclude duplicates across roles. No closed
exam or other source shards. No training.

Require the same first and second mention, no earlier alternative,
a single ID for each spelling and unchanged other IDs in all four
substitutions. Take the longest eligible gap per story in source
order. Keep the latest 288 prior IDs, padding on the left with
a distinct earlier story excluding either name when necessary.
Remove training matches for the 96-ID query and either spelling
of the 64-ID cue record. Exclude reused F325 name queries.
Take the first **72 per band** in shard and row order, balancing
each shard's contributions across the three bands as in F325
with a cap of 32. Reserve eight per band for setup. Stop as
blocked below 72 in any band, with no replacement panel.

Require 24,000 distinct 64-ID background records and two padding
records from separate unused documents in the same four shards.
Draw an interior offset where possible, using seed 4131. Exclude
exact F257 training matches, duplicates, the target records and
any reused F400 filler records. Store all records before queries.
In a 24,576-record bank place each report story's three consecutive
records at a random offset 2–61 in a different random segment of
64. Shuffle addresses independently. Use seed 4132 for the spelling
coins, layout and unrelated controls. One bank and its complete
spelling reversal, with no selection across seeds.

## Replay the frozen policy

Query with the last 96 IDs. Keep [F400](../00400-subword-backtrack/README.md)'s
frozen Tree width 64, Rare literal control, two-candidate reader
pricing and their acceptance rules. Use the anchor alone, its two
immediate predecessors followed by the anchor (Walk), or unrelated
fillers replacing those predecessors. Append the 96-ID query.
No boundary, distance, true location, edit pair or target label enters
search. Compare Force, Hard and Soft with the original 96 and
the proposed 160 most recent IDs in the short view. On acceptance
Soft gives the long reader 75% weight and otherwise 6.25%.
Hard takes long on acceptance, short otherwise. Force always takes
long. No posterior update at this one target.

Fix each route and decision across both spellings for primary
scoring. Also report live pairs using the two separate index
builds. Count a win only if each version strictly prefers its own
next name. Compare Recent alone, Suffix, Full and Located. The
extra 64 recent IDs are available to the fallback and are not
used to search. Exact matching against that part of the index
is outside this test.

## Checks and decision

Verify archives and exclusions, all edits, temporal order, hashes,
costs and cue visibility. Per pilot band require at least two of
eight Located wins. Require invariant Suffix and no wins from
a missing cue. Check the true anchor produces the exact Full
history and prediction. Repeat F386 pricing on 32 cases and
reproduce F407's primary counts. Stop on failure, nonfinite
output or a stage over 20 minutes. Verify by exact replay, then
recount independently on CPU.

Primary test is fixed Tree Soft Walk with short 160. On this
new panel preserve at least the fraction 111/116 of Recent wins
and half of the older fixed Tree Soft Walk wins at short 96.
If there are fewer than eight such older wins or no Recent wins,
stop as inconclusive. Require at least five points net over
Recent and a positive paired lower 95% bound. A point miss is
negative, a bound miss alone inconclusive. Repeat against
the same reference for Rare. Use 5,000 paired resamples within
bands with seed 4133 and hold the index fixed. Report gains
and losses, controls, acceptance, costs and per-band counts.
Compare short lengths at fixed retrieval, both indexes and
the two controls over older cues as diagnostics. Only the
primary test decides. Different open stories in the same corpus
cannot establish performance on ordinary text or unseen domains.
