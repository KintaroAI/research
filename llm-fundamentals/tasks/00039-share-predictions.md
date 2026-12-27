# 00039 · Can the Transformer help the tree at a change of text?

**2026-12-27** · [F00052](../00052-share-predictions/README.md)

[F00050](../00050-new-passages/README.md) found that a cautious suffix
tree won overall while the joint Transformer scored better immediately
after switches. Many switches cut through words. Test whether sharing
predictions helps on the same passages when switches move to word boundaries.

## Fixed forecasts

Use CPU inference only. Freeze the same F00049 tree and F00033 joint
Transformer. At each ending the tree gives the shorter prediction weight
eight times the number of distinct answers seen there. Its longest ending
is eight characters. Use the Transformer's 27-way distribution over letters
and space with F00050's overlapping blocks of at most 128 inputs, stride 121.
Keep 8–128 preceding characters even for the last target.

The **primary** forecast assigns 75% probability weight to the tree and 25%
to Joint 27. Mix distributions before scoring the observed character.
Controls are the tree alone, Joint 27 alone, a fixed 50/50 probability
mixture and the F00025 causal mixture. The latter begins at equal weights,
updates from the two likelihoods only after each observation, and uses a
symmetric 1/256 switch probability. No training, weight search, source
labels, boundary signals or resets. Evaluate all systems at identical target
positions, discarding only the first eight characters per stream as context.

## Matched schedules

Use the F00050 primary and shorter confirmation passages, visit scales
512 and 64 and both starting sources. Reproduce the original ordered
streams and their tree and Joint 27 losses. Check the four uninterrupted
passages too. Then construct one alternative schedule per mixed stream.

* Regenerate the same ordered list of visit roles and lengths as F00050,
  including adjacent visits to the same source. Within each source, map
  the original cumulative internal visit endpoints to positions immediately
  after the nearest space. Keep endpoints strictly increasing. If choices
  collide, minimize the total absolute displacement over ordered endpoints,
  preferring earlier positions on ties. Keep the beginning and end fixed.
* Consume each source in its original order and retain every byte. No
  padding, trimming or inserted separators. Check that the source sequence
  and true switch count are unchanged, both sources reconstruct exactly
  and no doubled spaces appear. A source can run out before the other
  finishes. Its final byte cannot move, so the last switch may still fall
  inside a word. Include it and report the exception.
* Count visits, actual changes, boundaries moved, displacement and switches
  immediately after a space in both schedules. Check timing and alignment,
  probability normalization, causality, archive identities and the absence
  of exact 128-character training overlaps in the new streams.

Report bits per character overall, per source, for the first eight targets
after the latest real switch, and for later targets until the next switch.
The initial visit counts toward overall and source scores only. Compare
the two schedules on the same texts. Moving a boundary also changes the
recent context and can change the Transformer's position in a block.

## Decision and stopping

First check the uninterrupted passages and original schedules. If the
75/25 mixture costs **more than 0.02** against the tree in both original
long primary starts, stop before constructing new cuts. Stop immediately
on failed integrity or causality checks and report omissions.

Otherwise require all of the following on the new schedules.

* Save at least 0.02 overall against the tree on each long start in
  **both** passage sets.
* Cost at most 0.02 overall against the tree on every short stream.
* Cost at most 0.02 against the tree on each source separately in every
  new mixed stream.

Report individual failures. Keep the other mixtures descriptive even if
one wins. The separate confirmation concerns a change of schedule on
open texts already tested in F00050. Mirrored starts reuse the same
characters. The experiment measures frozen prediction on familiar sources.
