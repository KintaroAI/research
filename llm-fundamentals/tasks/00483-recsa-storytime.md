# F495 · Can the teacher thank the right child after a whole story?

[F480](../00480-recsa-layerwise/README.md) used 512 name pairs.
Zero put the clue beyond the potential reach of four local
layers. [F431](../00431-recsa-distance/README.md) inserted
unrelated text across the gap. Here the reader has a reason to
return to the earlier name after an intact story ends.

Use the terminal [F435](../00435-recsa-length/README.md)
DenseLong and LearnedLong (TTTT), and F480 LocalLong (LLLL),
LocalFirstLong (LLTT) and TreeFirstLong (TTLL). Freeze weights
and F415 pools. No learning or timing comparison. Keep one
1,024-position row including the answer placeholder, original
rotary settings and F480 forward precision.

## One fixed construction

Count before any model scoring. Recover F146 report stories from
the start of data49 and prove byte identity through the truncated
last story. Exclude that story. Of 10,830 complete stories, 92
reach 512 IDs and 28 reach 640. Over all stories and F258 name
IDs the maximum first-to-second token onset difference is 373.
A controlled frame is needed for these names.

Use the F257 tokenizer. Exclude old F258 canonical stories,
the entire 8,192-byte report rows sampled as prefixes by F228
and F242 (including unused parts of those rows) and the first
300,000 report bytes covering ordinary F480 cost rows. Select
complete unmodified story bodies of 450–810 IDs for Long and
80–108 for Short. Neither name may occur in any body as a
case-insensitive ASCII word. The body must admit at least one
pair. In report order permute the remaining stories twice with
one NumPy generator seeded 4951, once for each length. For
each assignment take the first qualifying unused story from that
permutation. Cycle through the following eight pairs eight times.

* Lily / Lucy, Sara / Rose, Anna / Emma, Mia / Amy.
* Tom / Sam, Ben / Max, Tim / Bob, Jack / John.

Use the text below with two blank-line separators, replacing
the bracketed items. For the second row of names replace girl,
She and her with boy, He and his or him as appropriate.

> It was story time at school. The children sat on a big rug and waited. Every day, one child got to read a story to the class. Today it was a little girl's turn. She had picked a book with a red cover and lots of pretty pictures. She felt a little shy, but all her friends were eager to hear the story. She sat in the big chair next to the teacher. She took a deep breath. She looked at all her friends and remembered what her mother had told her. She could do it! The room grew quiet. The teacher smiled at [early] and said, "You can start now." The little girl opened the book and began to read.
>
> [story]
>
> When the story was over, the little girl closed the book. The children clapped. Even the child who was usually noisy had listened all the way through. Everyone wanted to hear it again. The teacher smiled at [late] and said, "Thank you, [name]!"

In **Long** and **Short**, put the name early and the pronoun
late. In **Near** swap them on each Long body. In **Blind**
use two pronouns on the same Long body. Keep the two spellings
of a pair identical except for the one visible cue ID. Predict
the two possible names on the comma after Thank you. Put the
same answer placeholder in both rows. Verify exact full-text
tokenization, every visible spelling and every answer location.
The models get no list of possible answers or clue location.
Only the scorer sees the requested alternatives.

## Controls before comparison

Stop on any unmet condition. Verify all terminal checkpoints
and pool identity. Reproduce F435 and F480 original scores
on the first eight examples per name distance group and confirm
zero outside local reach in the old 512. Confirm 64 distinct
complete bodies in each length, eight examples per name pair.
Every Long query must be at least five blocks of 128 after the
early clue. Every Short and Near cue must be reachable. Check
all four text variants per spelling, tie handling and scoring
direction. Require full retrieval of every name by a literal
copy of the sole visible candidate ID where present, and none
when absent.

Require all five readers to solve at least 16 of 64 Near pairs.
Require a reader with global attention to solve at least 32 Near
and 16 Short. This tests simple supplied-name access and reuse
after a complete but shorter story. These floors are well below
F435 DenseLong's 386/512 intact wins. Require equal Blind scores
on both variants and zero wins. Alter the held answer and later
positions and require identical scores on a sample per reader.
Before scoring global Long answers verify that all-local Long
scores match between spellings in every pair. Requalify on
implementation changes. A failed control blocks the comparison
rather than becoming evidence about global access.

## Main test

A strict pair win requires both edits to favor their matching
answer. Independently report the half-change in log odds in
bits and counts by name pair, plus direct opening of the early
cue group at the final query in any tree layer. Require trace
agreement with plain inference. Direct opening can miss an
indirect relay, especially when local layers come last.

Judge each global reader separately. Use F480's ten-win
criterion against Local, here all 64 trials beyond reach.
Require ten more strict Long wins, wins on at least three of
the eight name pairs and a positive lower paired 95% percentile
bound over Local. Use 5,000 resamples within name pair with
replacement, seed 4952. A point miss is negative. An interval
miss alone is inconclusive. Report paired differences against
DenseLong and the full tree descriptively, plus the near-to-far
loss on identical bodies. No reader's Long results determine
qualification or select the panel.

Limit conclusions to the tested readers and this single fixed
frame. Name pairs repeat. Long and Short use different stories.
The eight alternative word pairs and the frame are fixed, so
resampling only tests variation across bodies. One matched
training path per reader. No claim about comprehension,
spontaneous generation, general retrieval or speed.

Save selected coordinates, templates, IDs, scores and paths.
Verify in a fresh process and audit separately on CPU. Stop on
any mismatch, nonfinite output or campaign deadline. No closed
material. Allow 60 minutes total.
