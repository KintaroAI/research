# F00139 · Can a dormant reader help on the very first return?

**Plan · 28 December 2026** · [Report](../00139-sparse-return/README.md)

[F135](../00135-live-arrivals/README.md) left one specialist
almost idle for 4,124 stories. [F138](../00138-invite-release/README.md)
saved 38.60% of forecasts on familiar frozen probes. One missed
invitation cost over a bit per character. Does that risk outweigh
the saving when the next passage is a genuine surprise?

## Paired continuations

Load both final Twice states independently with optimizer clocks
and moments. Use all twelve F135 pairs, six per starting seed
2702 and 2703. Run eight fresh short histories per pair, indexed
by episode 8 × trial + draw. These share fitted weights and earlier
experience. The 96 episodes are not 96 independent model fits.

Take 320 new 129-byte passages per episode, one per GPT-3.5 story
from TinyStories shard 16 then 17 if needed. Select a random
excerpt. Use 768 disjoint Shakespeare passages from the F101
Gutenberg text. Follow the existing lowercase letters and space
normalization. Reject any common 48-byte span with the F128
initial training, probes, Fresh and Control arrays, F133 Plain
streams or another selected passage. F128 covers all Shakespeare
training rows of F135. Keep the closed exam sealed.

Pair the ordinary stream with the same stream replacing one
uniformly chosen row in each of eight consecutive 32-row blocks
after 64 initial stories. Randomly assign the sparse version to
A or B per episode. Use NumPy default_rng seeds starting at
1392701 for data and 1392800 for schedules. No condition, time
of return, language tag or cross-episode adaptation enters the
model. Check identical outcomes before the first replacement.

## Isolate access during continuing learning

Use [F138's rules](00126-invite-release.md) unchanged, fixing
each busy reader and its cutoff from its last 1,024 F135 updates.

- **Always** mixes both suffix predictions from equal initial
  weights, reweighting only after observing each character.
- **Prefix** keeps the winner on the first 32 targets, reader
  zero on ties.
- **Invite** runs the busy reader. On prefix loss above its
  mean plus one sample standard deviation, pay for the second
  prefix. Mix until the prefix winner leads by eight bits on
  the suffix. Include the crossing target before releasing.
- **Busy** alone and the quiet reader alone are diagnostics.
  They cannot change training. Show the cost of a missed call
  and whether the quiet reader ever helps.

All three predict on the same evolving weights. Record both
pre-update losses as in F135, then update just the lower-loss
reader over all 128 targets, first on ties. Continue one AdamW
step per passage with rate 0.0001 and norm clipping at one.
Score the last 96 targets in bits per character. The paired
forecast used to allocate training remains necessary. Count
that work separately from the inference comparison. No sparse
training, new copies, replay or feedback from the probes.

## Decision

In each seed pool, require each conditional rule to be within
+0.03 bits per character of Always on the **first return**,
returns 2–8, ordinary passages in the sparse stream and plain
controls. Exclude the first 64 common rows from judgment.
Require at least 35% fewer inference forecasts per seed and
condition as in F138. Require Busy to lose over 0.03 on the
first return in each pool to establish a meaningful challenge.
Show all eight return positions, worst individual misses,
invitation rates, training winners and story cost. Contrast the
different rules on the exact same passages. Show variation by
starting pair and avoid treating 48 first returns per seed as
a high-precision tail estimate.

Time actual cached CPU forecasts including both prefixes when
called, in the spirit of [F116](../00116-prefix-agreement/README.md).
Choose one independent uniform timing row per 32-row block
and also time the first replacement and its matched control.
Only the eight uniform choices count toward overall speed.
Use one thread per worker, warm up with synthetic bytes, rotate
order across three rounds, and report time for each condition
and first arrivals. Use the same precision across rules. Count
96 sequential suffix forecasts after processing the available
prefix. Require at least 10% less aggregate time than Always
in both conditions on both runs. Rank passing rules by time
only if the order repeats. Report fixed storage including
inactive weights and moments. Timings exclude the separate
training step. Report its cost.

Stop as inconclusive on contamination, hidden state divergence
before replacement, invalid losses, a mismatch in dispatch or
per-target losses beyond numerical tolerance, or a different
deterministic repeat. Check against the archived openings,
independently reconstruct routing, score and cost, compare
cached forecasts with full attention, and repeat from scratch.
No tuning on failures. If first uses fail, separate omission
from premature commitment before changing thresholds.
