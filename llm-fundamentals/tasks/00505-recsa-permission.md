# F517 · Can the locator avoid disturbing an intact story?

Preliminary [F516](../00516-recsa-transferage/README.md) recovered 88
interrupted pairs but lost 21 of 295 intact wins, gaining three new
ones. Can the same evidence used to find an address decide whether
it should affect this answer?

## Change only the permission to use a located group

Replay the F516 frozen predictions at the final question on all
384 open stories at 16K, both edits, both placements. Use the same
Group lookup. The locator scores the near pool of visible mentions
56 to 511 positions away and earlier candidates at least 512 away.
Use the earlier tree winner and the best local score from F452.
Both edits share scores. Keep one decision for the pair.

* Group always shows the earlier proposal with apparent age 128.
  Local uses the unchanged Age4 reader. Neither receives the cue.
* **Choose**, primary, uses Group if its cosine exceeds the best
  local cosine. Ties favor Local. Empty local sets select Group.
* Blend the two vocabulary distributions with Group weight
  sigmoid((remote − local)/.07), the F452 Bounded rule. Empty local
  sets use F452's weight. Report paired name preferences only for
  blends because the archive lacks all other vocabulary scores.
* Equal always gives half the weight to each. Rotate the hard
  decisions and the blend weights by half a panel as matched controls
  within placement. These controls can indirectly encode placement.

## Decisions

For Choose and Blend separately require at least 95% of the same
intact Local wins and 90% of the same interrupted Group wins.
For a combined advantage require both retention tests, ten net wins
over always showing Group, and a positive lower bound on that gain.
Separately test whether assigning the weights to the right example
gains at least five combined wins over rotated assignment with a
positive lower bound. Report identities, changes and counts. Point
misses are negative. Confidence-only misses are inconclusive. Draw
5,000 paired bootstrap samples of 192 whole rotation pairs keeping
both directions and placements together, seed 5171.

## Qualification

Bind verified F516 and F452 scores, check the two source forecasts,
rebuild proposals and the archived weights from the cosines. Verify
edge cases, invariance of the rule to answer and placement labels,
probability mixing and retention boundaries. No training or closed
exam. Repeat in a fresh process and independently recount on CPU.
This is an offline comparison. A hard decision potentially saves a
second reader pass. Local key generation and search still have costs.
