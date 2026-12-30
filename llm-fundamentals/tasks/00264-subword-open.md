# F276 · Does opening a recursive root reveal a matching passage?

**Input amendment before admission or any learned scoring.** [F275](../00275-subword-synopsis/README.md)
provided 56 eligible hard report groups against a minimum of 64.
Require [F278](../00278-subword-expanded/README.md) to pass that same
gate over six open shards with the same F275 sampling and lexical rules.
Review its new preview before use. All models, endpoints and thresholds
are unchanged. The F275 lexical rules below run on F278 only.

Use this expanded sample to compare the
first 16 IDs of a TinyStories synopsis with IDs 33–96 of its story.
No fitting or model selection. The two lengths create a problem.
A 16-ID summary and a 64-ID summary may use different coordinates.
Try descending to the same level before comparing. Report actual
child messages separately from children reconstructed using a
single saved root. Keep the closed exam sealed.

## Competing views

Use both [F263](../00263-subword-recursion/README.md) checkpoints,
with Mean primary. Also use [F270](../00270-subword-binary/README.md)
Sign, the immediate hard 64-byte root, as a compressed comparison.
Do not select on F270 results. Keep intermediate edges and synopsis
summaries FP16 for all three. The reduced cost applies to each saved
64-ID passage, not to the query. Use the RTX 4090 with the same BF16
Flash and dynamic range as F263.

* **Root**. Concatenate the two normalized slots at each length.
  Subtract the position-specific mean over 256 independent F263
  validation blocks at each depth separately, then use FP64 cosine.
* **Open**. Start only with the serialized 64-ID message. Expand
  twice, stopping at four predicted 16-ID children. Compare each
  with the synopsis. Use the largest cosine. Use validation features
  from the same free descent to center the four candidates, with
  one common center for all four positions. Also report the mean
  score instead of the largest.
* **Stored**. Use four actual 16-ID child messages with matching
  calibration and the same maximum and mean. Costs 4,096 bytes.
* **Unpacked**. Decode the two texts fully from their respective
  saved messages. Compute cosine of ID count vectors weighted by
  inverse square root of one plus training counts. Use the same
  weighting on true text. Compare recovered ID fraction, intact
  leaves and exact passages. Every word in this view must come from
  the saved messages.
* **Language**. Use [F258](../00258-subword-dense/README.md) on the
  original texts with the same 16 and 64 ID lengths. Compare the
  mean input embeddings and contextual output averages, centered by
  length on the same validation blocks. Compare all the F275 lexical
  rules separately.

Use complete forward and backward galleries and the F275 orientation,
tie and rival rules. Score the full preselected hard and random
episodes with no selection by an answer, model output or human rating.
Keep the labels out of feature construction. Also exchange the four
root messages cyclically within each episode, keeping answers fixed.
Exclude the pilots from the main scores.

## Decision

Primary endpoint is Mean Open on the hard **two-way** comparison.
Require at least 60%, a lower 95% bound above 50%, positive paired
lower bounds against both the unopened root and the rotated control,
and both directions above chance. Use the F275 units, seed and 5,000
draws. A stronger claim beyond lexical matching additionally needs
positive lower bounds over every preregistered F275 lexical rule on
that comparison. Do not claim general language understanding even
on success. Some synopsis facts may be absent from the passage.

Check F275 and its blinded preview, exact initial replay against the
archived models on fixed blocks, known-answer and damaged controls
including positional remapping, responses from bytes after source
erasure and no influence of another passage on an individual feature.
Require finite scores and exact packet and text reproduction in a
fresh process, plus independent CPU recount of the primary outcome.
Stop on any failed setup or replay or any command over 35 minutes.
