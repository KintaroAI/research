# F500 · Was the story separator hiding the child's name?

[F495](../00495-recsa-storytime/README.md) solved 46–58 of 64
nearby name pairs but zero after a complete short story.
Each story began and ended with a blank line. F146 explicitly
put this delimiter between different training documents. Could
a single newline at each boundary recover the same question?

## Change only the two separators

Keep [the exact F495 frame and assignment](00483-recsa-storytime.md),
all 128 bodies, the same eight pairs, both name placements,
two spelling edits, the blind control, every reader, mask,
checkpoint and decision criterion. Keep even the first 118 IDs
of each prompt. In each prompt remove one ID 198 from the pair
immediately preceding and the pair immediately following the
story. Prove this is exactly the retokenized single-line-break
text. Do not change line breaks inside the book. Keep the
1,024-position rows by adding two more unused padding IDs.
The prediction now moves two positions earlier relative to
the far name, with Long queries at positions 640–918, still
at least five local blocks after the name. Near queries stay
seven positions after the name. This also shifts absolute
positions and tree group alignment by up to two IDs. An
improvement would not by itself identify a learned reset.

## Qualification first

Use GPU 1 with the same precision. Verify every F495 source,
checkpoint and prior control. Replay the original F495
controls here before changing the separators. Compare strict
win indicators. Permit up to two changes per 64 Near or Blind
pairs, and one per 24 earlier benchmark anchors per reader
for possible device rounding. Require exact Blind erasure
and zero Short wins on all five original readers.

Run F495's supplied cue and Short checks again with single
newlines and require the original floors. Every reader needs
at least 16 Near wins. At least one global reader needs both
32 Near and 16 Short. Require zero Blind and all answer-change
and copy controls. Record every score even on failure. If any
control fails, stop before Long and close as blocked. No new
wording, threshold, formatting variants or tuning.

## Only after passing

Require equal all-local Long scores on all pairs before
admission. For the four global readers repeat the original
test. Require ten more Long strict wins than Local and wins
on at least three name pairs. Also require a positive lower
bound over Local using 5,000 paired percentile draws within
name pair, seed 4952, 95% interval. A point miss is negative,
interval miss alone inconclusive. Report signed influence
in bits and direct tree openings. Compare to each other
reader and to Near descriptively.

Report both Short and Near changes relative to the same
device's two-newline control. Include paired intervals on
the 64 questions for each. This is a reused open panel on a
single wording and practice run. Keep closed text sealed.
Save raw arrays. Recompute in a fresh process and audit
independently on CPU even on a failed control. No learning.
Allow 45 minutes total.
