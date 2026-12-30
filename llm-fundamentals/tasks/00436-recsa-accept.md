# F448 · Protect recent evidence when rereading a retrieved passage

[F445](../00445-recsa-reread/README.md) recovered 60 interrupted
pairs by copying a retrieved fragment before the last 32 visible IDs.
It also damaged intact stories. Can the reader decide whether to use
the new prediction? A two-expert gate must act on information available
at prediction time and cannot consult the two names being scored.

## A record of the last 32 words

Freeze all F445 paths. Use the same Recent, Copy and Wrong 1,024-token
inputs on the same 128 stories at each placement and length. In one
extra pass over each view collect the actual token costs of the last
32 visible IDs. These are observed at decision time. The locator used
those 32 words to pick an address. The resulting comparison of fit is
a retrospective diagnostic. It is not online out-of-sample validation.

* **Equal** averages the two vocabulary distributions from Recent and
  Copy with equal probability. Also check an equal mixture with Wrong.
* **Choose** picks Copy if it assigns higher likelihood to the last
  32 visible IDs than Recent. Use Recent on ties.
* **Soft** gives Copy weight sigmoid(ln(2) × bit savings on those IDs).
  Implement the mixture in log space. No calibration temperature.
* **Shift** rotates the Soft weights by 64 stories within placement,
  preserving edits. This is a displaced control that needs the panel,
  unavailable to an online reader.

Use the same formula for every vocabulary item. No renormalization
over the two candidate names. Score the actual edits separately and
then recombine for strict paired wins. The primary method is Soft.

## Decisions

Success requires at both lengths at least 90% of Copy's interrupted
wins and 90% of Recent's intact wins. Require at 4K at least ten
additional intact wins over Copy and ten interrupted wins over the
equal mixture using Wrong, with paired lower 95% bounds above zero.
Also evaluate Equal and Choose under these rules. A separate evidence
claim for Soft requires at least five additional combined intact and
interrupted wins at 4K versus both Equal and Shift, with positive lower
bounds. Count a story twice only if both placements win and resample
the two placements together. Use 5,000 draws and seed 4412. A point
miss is negative. An interval-only miss is inconclusive. Report the
same effects at 16K. All decisions concern a reused development set
and one reader.

## Gates

Bind the archives, reproduce F445 scores and observed suffixes, check
aligned next-token losses against direct indexing and verify that later
tokens cannot affect earlier predictions. Test synthetic limits, mixtures
and decisions. Stop on nonfinite values, replay mismatch, failed inputs
or exhausted budget. Save all scores, costs and decisions. Recalculate
in a new process and independently audit all mixtures, thresholds and
paired intervals on CPU. No training. This comparison prices two reads
and an exhaustive lookup. It does not claim deployment efficiency.
