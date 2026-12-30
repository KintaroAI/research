# F409 · Can paired current text repair an old search index?

[F406](../00406-subword-keydrift/README.md) found that Practice
could still read an earlier archive. Retrieval using current quotes
against its original keys fell from 24.80% to 11.58%. Refreshing
the index from old roots reached 39.38%. Can the writer change
without requiring a pass through the archived roots?

## Current text supplies the only anchors

Freeze the original Split and later Practice checkpoints. Reproduce
[F373](../00373-subword-scales/README.md)'s schedule as reused by
[F396](../00396-subword-stableforecast/README.md). Take the clean
text of its first 2,048 training windows of 128 subwords, giving
16,384 16-ID inputs. Both writers see the same pieces. Match the
F406 128-row batch and FP16 projected quote keys exactly. Use the
next 1,024 training windows only to check held-out anchor cosine.
They were used for training the writers and are held out of the map.

Fit only the following closed-form transformations. No archive key,
record, quote, hit or target may enter that fit. No tuning. Compute
the maps in FP64 on the raw 128-coordinates, before normalization.
With input X and output Y, center both on the fit anchors and add the
target mean back at application.

* **Shift** only moves the mean. **Orthogonal** uses U times V
  transpose from the SVD of centered X transpose times centered Y.
* **Ridge** solves the centered least squares problem with diagonal
  penalty 0.01 times the mean diagonal of X transpose times X.
  Apply it to each new quote to predict its original Split key.
* **Wrong** repeats Ridge with the target anchors shifted by 8,192
  rows. The same marginal keys remain available without the pairing.
* **Reverse** fits Ridge from Split to Practice instead. Apply it once
  per original bank mean and keep the new queries unchanged. Affine
  transformation commutes with averaging the four unnormalized keys.
  This route needs the old unnormalized mean to remain available.
  **ReverseWrong** breaks the pairings the same way.

Bind all maps before scoring. Reuse F406's 8,192 literal quotes
and two full 1,024-record banks. Use the exact F406 scans and
statuses, including the original Initial, incompatible Practice Saved,
Practice Fresh and Practice Refresh results. Report top one, top ten,
retention of previous first-place hits, and the joint event of finding
and exactly decoding the record. For mapped retrieval this always
uses the Practice decoder on the old roots. Count exact overlap
of query inputs with the 16,384 fit anchors after fitting, then report
top one separately on absent quotes. Keep all bank candidates.

## Decisions and checks

**Primary** asks whether Ridge closes at least half of the loss
from Initial to Saved, improves on Saved by at least five percentage
points and beats Wrong. Require positive paired lower 95% bounds on
the gain, the gain minus half the loss and the gain over Wrong.
**Secondary** asks whether Reverse beats Ridge by two points and
beats ReverseWrong, requiring positive paired lower bounds on both
differences. Point misses are negative. Uncertain intervals alone
are inconclusive. Other controls are descriptive. Resample records
within each bank, grouping all four quotes, using 5,000 paired
percentile draws and seed 4091. Intervals condition on this panel,
the writers, fitted maps and two fixed candidate banks.

Check the schedule hash, matching frozen writer and key digests,
reproduction of all four reference searches, bank size, quote
ordering and F406 old reads. Require a loss of at least five points
between Initial and Saved, and at least 7,500 quotes absent from
fit. Before scoring verify a known orthogonal transform, a regularized
linear system, the shifted pairing, means before versus after affine
mapping, subgroup counting and decision boundaries. Stop on failed
checks or nonfinite values. Replay all maps, embeddings and ranks.
Independently verify fitting equations, ranks and outcomes on CPU.

No weight updates, no closed data. Budget 12 minutes per stage
and 30 minutes overall. A positive result does not remove the need
for both writers during calibration. These are reused literal quotes,
one version change and one type of text. Full scans measure search
compatibility only.
