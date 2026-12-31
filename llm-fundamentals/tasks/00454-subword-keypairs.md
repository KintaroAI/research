# F466 · Replicate the 28-bit message with exact keyword controls

[F463](../00463-subword-envelope/README.md) found that 28 learned
bits and 14 literal subwords could beat 16 literals. Freeze all
weights and formats. Use an independent story panel and an
additional panel where each sender has exactly the same two
Rare IDs as its donor. Test whether the rest of the message
still helps. No additional training, model selection or exam use.

## New stories

Use open TinyStories shard 43 with [F257](../00257-subword-corpus/README.md)'s
tokenizer and the [F348](../00348-subword-gap/README.md)
canonical document checks. Exclude all source shards listed
in the F257 manifest plus shard 42 from the candidate set by
casefolded, whitespace-normalized whole-story matching.
This covers the F257 training and report streams and F463's
two open panels. Remove duplicate stories within shard 43.
Do not claim this shard has never been used anywhere else.

For each surviving story of at least 88 IDs, choose one 86-ID
window uniformly with text on both sides using PCG64 seed 4661.
Reject blank-line crossings, duplicate 48-ID messages and
duplicate sequences of the last 16 IDs and first eight targets.
Shuffle with the same generator. Use the first 9,216 as a reserve
for 8,192 ordinary report stories.

Group the remaining stories by F463's exact ordered pair of Rare
IDs in the earlier 48. Take the first two stories per group,
one pair per distinct tuple. Use the first 2,560 eligible groups
as a reserve for 2,048 matched pairs. A feasibility check of the
shard before duplicate and training-overlap filters showed over
4,000 distinct eligible tuples. No forecasts were inspected.

Exclude any story whose 48-ID message or last 16 IDs plus first
eight targets occurs in the F257 training stream. Drop the entire
pair after either member fails. Take the first 8,192 ordinary
survivors and the first 2,048 pair survivors. Order the matched
panel with partners half a panel apart. Ordinary donors use the
same spacing in the shuffled ordinary panel. Each story appears
in just one pair and one panel. Both panels are open development
material. Keep the closed exam sealed.

## What is fixed?

Use the same two independent frozen language models from F463,
its Joint writer, six checkpoints, frequency table and Huffman
book. Serialize every evaluation packet. Read back the stored
bytes before scoring. Apply F463's same 16 layouts, paired
controls and scoring of immediate, first and delayed targets.
Score Early repeats and New targets with the original masks.
Report transmitted bytes and positions, including the six-bit
count and padding of each 28-byte Huffman suffix. Include model
cost separately with F440's fixed four-byte calibration value.

JointBit, MeanBit and Random each store 28 bits in front of
14 exact IDs. For the displaced controls exchange only that
field, keeping all literal IDs and the reader unchanged.
In the matched panel, swapping a Rare message with its partner
must preserve its entire file and therefore all its forecasts.
Verify the same invariance for the adapted Rare version. The
stories remain natural. Matching two keywords still leaves
many other lexical and structural differences between stories.

## Decisions

Use both of the following tests. Require every gain to meet
its margin and have a positive lower paired 95% bound. Draw
5,000 PCG64 bootstrap samples of donor pairs, using F463's
same draws for corresponding estimates. Call missed points
negative and bounds-only misses inconclusive.

* **Ordinary replication.** On the ordinary panel keep F463's
  primary rules unchanged. JointBit must save at least .02
  bits per immediate target over raw 14, raw 16, literal Rare,
  adapted Rare, adapted Tail and displacement. On Early repeats
  require .20 against raw 16 and displacement. Also report
  the separate learned-writer test against Random and MeanBit
  with .02 each. Report those comparisons on the matched panel
  too, keeping it separate.
* **Beyond the two keywords.** On the matched panel require
  JointBit to save at least .02 bits against the swapped
  JointBit message and against both Rare readers, each on
  immediate targets and on New targets. New targets are
  absent from the entire 62-ID history, the partner's earlier
  48 IDs and previously revealed answers. Require this and
  ordinary primary replication for overall success. These
  conditions test information beyond those particular keywords.
  They cannot distinguish semantic abstraction from additional
  lexical or stylistic clues.

## Before scoring

Verify F463's successful report, inputs, checkpoints and
pretraining dependencies. Reproduce every packet and
forecast in its original F348 panel exactly. Require at least
500 ordinary and 150 matched Early repeats and 10,000 New
targets on each panel. Repeat F463's raw history tests on
each new panel. Require 62 to save at least .10 bits over 16
and at least .20 on Early versus both 16 and displaced 62,
with 16 also beating 14. On the matched panel require raw
62 to beat displaced 62 by .02 on New targets. All gains
need positive lower paired bounds.

Check all stories, ID alignments and donor pairs, exact
keyword equality under swaps, first-target causality,
serialized padding and threshold logic. Stop before any
new learned forecasts if qualification fails. Stop on
nonfinite scores or campaign end. Requalify after changes.
Reproduce terminal results in a separate process and
independently audit packet fields, story provenance,
eligibility, costs, intervals and decisions on CPU.
