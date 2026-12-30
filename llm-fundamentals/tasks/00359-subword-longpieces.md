# F371 · Can a directional forecast climb one level?

[F354](../00354-subword-relative/README.md) learned the preceding
and following directions on 16-subword messages. F359 and
[F369](../00369-subword-chronology/README.md) tested all 24
orders of four pieces. At the next level, can the same heads
read the order directly, or must we reopen each 32-ID summary
into two 16-ID children? A comparison of reopened messages to
re-encoding their text follows [F364](../00364-subword-reencode/README.md).

## One frozen Split, five input paths

Use the original 8,192 open F359 windows and independently shuffled
positions. Start each first fragment at zero-based 32. Take four
32-subword pieces at stride 32 or 48, preserving the corresponding
F359 permutation. This extends the text seen in each condition.
Rank without position input. All evidence comes from within
each piece. Calculate the 16-ID and 32-ID normalization on the
first 65,536 separate validation IDs, without report statistics.

Use the same student for both predictions and targets. When using
two child messages for an edge from A to B, predict B's **first**
child from A's **last** child. Add the reverse request from that
first child to the preceding last child. Use the two similarities
and F359's sum over links, tie rule and metrics. Include

* **Original**. Use both children obtained from the writer.
* **Direct**. Use the original heads on one 32-ID root instead.
* **Reopen**. Expand the stored root and use its children.
* **Reencode**. Decode the text from the root, feed it back
  to the encoder in pairs of 16 and use those children.
* **Displaced**. Use Original targets with the forecasts rolled by
  one report story, preserving shuffled positions independently.

Save cost matrices and IDs for independent verification. Count exact
IDs, whole pieces, all four intact and exact orders among intact
cases. Original needs 2,048 bytes per piece, the others can start
from 1,024 bytes except Displaced which is a damaged control.
Report the 56-byte packed-ID alternative. No byte advantage claimed.

## Decision

Touching pieces are primary. Require Original to recover at least 40%
of full orders, a margin of 20 points over Displaced, and the writer
to restore at least 90% of complete 32-ID pieces. Missing a control
makes the comparison inconclusive. Test whether **Reopen** preserves
ordering to within five percentage points of Original and exceeds
Direct by at least ten points. Use the same thresholds for the
separate Reencode comparison. Require paired lower 95% bounds above
−5 points against Original and above zero against Direct. Use F359's
5,000 story resamples. Point misses are negative, interval-only
misses inconclusive. Report separated pieces descriptively. If
Direct itself is good, a negative difference test would not mean
that the root is useless.

Preflight must reproduce F359 Split paths and student edge scores
on both original panels. Check the read and write routes against
the published F356 routines, and that replacing the other half of a
64-ID group cannot change a stored 32-ID root. Test the original
direction with synthetic controls and require unchanged frozen
weights. Repeat all measurements and independently inspect restored
text, ordering scores, subsets, paired differences and verdict on
CPU. Limit each stage to 90 minutes on GPU 0. Stop on failed setup,
nonfinite results or evidence of inputs from a different piece. No
closed exam, training, new model selection or gap tuning.
