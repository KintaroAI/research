# 00034 · Infer the number of action groups

**27 December 2026** · [C43](../00043-unknown-count/README.md) · [C42](../00042-learned-cuts/README.md)

C42 recovered 2,141/2,147 fresh ambiguous splits with six slots. Does
recurring content still reveal both the count and the cuts without slots?
The two original streams still contain exactly six calls per trial.
This tests removal of a hint, leaving variation in the true count for later.

## Protocol

Use the pinned C42 open histories on CPU, seeds 0 and 1, 1,280 raw strings
per seed. Keep trial edges and piece lengths two or three. Withhold all
original cuts, piece count, dictionary, cue, tiles, targets, success bits,
other arms and future inputs from the parser. Share its pre-update choice
across the six cues. Only the downstream correlation learner sees the bits.

For n raw moves consider every integer k from ceil(n/3) to floor(n/2).
Give every feasible k the same prior probability. Given k, assign equal
prior mass to every length pattern. Score a spelling by its count divided
by the sum of counts for spellings of the same length. This conditional
normalization ensures that every k has likelihood 2^(-n) at initialization.

- **Infer** chooses k by the mean product of spelling probabilities over
  that count's patterns. Choose the highest-product split within the
  winning k. Maximize count probability first so counts with few legal
  splits do not automatically win on the strength of a single split.
- **Blind** uses uniform probabilities within each length. Its count
  is uniform over feasible counts and its split uniform given that count.
  Use two shared uniform integers per trial in count then split order,
  each from range(lcm(1..56)) using Random(4300 + seed). Break ties by
  draw modulo number of winners, ordered by count then lexical lengths.
  At most 56 patterns occur within any one feasible count here.

Use exact arithmetic. For both arms start from C42's twelve unit counts.
After choosing, distribute one update across all splits of all counts
under the learned posterior, including the count and pattern priors.
Keep C42 rounding to 1/65,536 count, halves up. Blind computes the same
update but ignores it for decisions. Use dynamic programming, evaluate
the same legal edges and verify against independent direct enumeration.

Compose all contiguous windows of the selected path. Keep C42's pooled
Pearson rule with only observed classes eligible. Pad unused slots with
identity maps to floor(n/2) for equal work and exclude padding from every
score. Count real windows, padded work, row updates and edges separately.
Retain C42 controls unchanged. Check all final frozen probes as in C42.

## Decision before running

At 64, 256, 640 and 1,280 report count accuracy and direction of errors,
exact splits on first presentations within each seed, repeats, cuts found
and proposed, preserved spans, and correct effects with and without width.
All lengths now admit multiple counts. Also report results on C42's
original fresh subset excluding lengths 12 and 18. Compare count accuracy
to the uniform control and disclose that an always-six guess would be
perfect on this corpus. A correct count alone cannot establish discovery.

Primary success requires strictly better count accuracy and exact splits
on first presentations than Blind on both seeds at 1,280. Report any gap
from C42 on its subset. Retain C42's early criterion of at least one more
correct effect per seed at 256 without final loss. Full recovery requires
4,608/4,608 longer answers. A final advantage needs at least one more cue
(384 answers) per seed. Mixed seeds or ties leave a lead inconclusive.
Stop on unequal search or padded budgets, leakage, control drift, archive
mismatch or disagreement with enumeration. Stop after these two arms on
both streams. No tuning, extra streams, new simulator queries or closed exam.
