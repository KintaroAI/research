# F281 · Matched training pairs for a hierarchical search test

Do two natural views of the same story give a learnable relation?
Create a controlled stream for comparing supervision from neighboring
text with supervision from an explicit synopsis. No fitting here.
Keep the closed exam sealed.

## Source

Start at data02 and process complete shards in order, at most through
data21, stopping when enough eligible rows exist. Confirm each full
source against [F146](../00146-story-depth/README.md) and each included
story against its exact bytes in that training stream. Respect canonical
exclusions from the two earlier F146 splits. Use the frozen
[F257](../00257-subword-corpus/README.md) tokenizer on each complete
stripped field. Use only the first occurrence of a story.

A record must have a summary starting with one of the six F278 hero
names followed by a space. Keep a passage of 64 IDs at story positions
33–96, its actual next 16 IDs at 97–112, and the first 16 IDs of the
dataset summary. Cuts can fall inside a word during training. Require
all three slices to have full length, two distinct query views, no copy
of a query inside its paired passage and distinct sequences within each
field across accepted rows. Reject a row if any contiguous 16-ID sequence
in the 80 displayed story IDs or the summary appears in the visible
[F278](../00278-subword-expanded/README.md) text, including pilots. Only
these visible sequences can be used for exclusion. Do not use the
answers, scores or any reader to form training pairs. This rule cannot
exclude shorter stock phrases or related plots.

## Matched contrasts

Draw 1,040 batches of 256. Shuffle eligible rows within the six hero
groups using seed 2811, discard incomplete batches, shuffle batches,
reserve the first 16 batches for diagnostics and fix the following
1,024 for training. Each batch shares the name in the synopsis. A learner
cannot succeed by matching that name alone. The name filter still gives
both treatments indirect information about the corpus. The next span
itself is ordinary story text. The supplied synopsis is explicit
supervision. Neither the grouping nor the data fields establish that
the story passage contains the requested information.

## Checks

Require 262,144 training and 4,096 reserved rows. Verify complete
source alignment, lengths, distinctness, grouping, overlap removal,
unchanged tokenization, blind field interfaces and the deterministic
draw. Check synthetic positive and negative cases including overlaps
at the final possible offset, duplicates and short fields. Use the
first 16 batches to report four-way retrieval in each query view by
word-ID count cosine, chance 25%. Four successive rows make a group.
Use both directions and equal votes for ties. Check identity, ties and
rotation. No lexical threshold for admission. These rows come from
the original reader's training stream, so use them only to check that
a new objective was learned.

Require bit-identical rebuilding of all selected arrays, separate
re-reading of every selected record by shard and index, and independent
recount of held decisions, exclusions and group membership. Stop on
failed controls, source or replay mismatch or command over 40 minutes.
