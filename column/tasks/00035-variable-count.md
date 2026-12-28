# 00035 · Count groups at matched input lengths

**27 December 2026** · [C44](../00044-variable-count/README.md) · [C43](../00043-unknown-count/README.md)

A constant guess of six was perfect for count in C43. Does the unchanged
parser read anything useful about count from the moves themselves?

## Matched streams

Reuse C43's pinned open maps, cue definitions, first 1,278 training tiles
and 192 test tiles per seed on CPU. Reset all parsing and cue statistics.
For each seed 0 and 1, shuffle 213 copies of the six (length, count)
combinations in product order (14,15) × (5,6,7) with Random(4400+seed).
Use 1,278 trials to balance the six cases exactly. For each pair (n,k),
shuffle a list of 3k−n twos followed by n−2k threes, then draw a uniform
original symbol of each length from sorted symbol names with replacement.
Use the same generator after the initial shuffle. Regenerate success bits
as in C39 with uniform hidden starts, Random(44000+10*seed+cue index).
A held-out probe stream uses 32 copies of each pair with Random(4410+seed)
and starts from Random(44100+10*seed+cue index). These new draws can repeat
strings. Only the probe tiles are held out of training.

## Three arms

- **Infer** and **Blind** use C43's unchanged online parser. Both see only
  trial edges, raw moves and allowed lengths. Blind draws a uniform count
  then a uniform legal split. Infer uses learned frequencies by length.
- **Known** receives the true count when choosing and updating, as in C42.
  It still solves the cuts. Compute the same forward, backward and maximum
  passes for all feasible counts but condition on the supplied count.
  Use the same tie draws as C43 for all arms.

Record each split before updating. Share it across six cues. Only the
downstream pooled Pearson rule sees success bits. Use C43's padded work
budget, frozen maps and standard final gC, guC, wgC probes. Keep earlier
trials, posterior weights, hidden positions, original symbols and outcomes
out of the other arms. Match search edges, padded maps and row updates.
Track actual scored windows separately.

Also measure transfer by length and count on the held-out probe stream.
Freeze both parser and winners. Use independent tie draws from Random(4420+seed)
in C43 order. Give each arm the same replacement index and width in calls
after parsing. Execute the winning map at that index in its own split and
compare the final button to the true substitution. A missing interval fails.
This extra test supplies location and width, and a different split may
still give the same effect. Report it separately from standard transfer.

## Decision and stop

At 64, 256, 640 and 1,278 trials track count, exact splits, retained
spans, correct cue effects and widths. Primary count test requires beating
both one third and Blind at each raw length on each seed at the endpoint
on all trials. Also require better first-seen count accuracy than Blind
averaged equally over the six cases per seed. Report every true count,
first-seen exact rates and repeats. Two cases have forced cuts given count
(14/7 and 15/5). Separate those. Require better first-seen exact splits
than Blind averaged equally over the other four cases on both seeds for
a boundary advantage. Always-six and the best length-only rule tie at one
third on all trials. Unequal repeat rates can bias pooled fresh results.

Keep C43's early criterion of one more effect per seed than Blind by 256
without final loss. A final lead needs at least one cue (384 longer answers)
on each seed. Full recovery needs 4,608/4,608. Check Known to distinguish
downstream limits. For the additional frozen test require more correct
buttons than Blind on both seeds for a lead. Ties or mixed seeds leave
a lead inconclusive. Stop for control drift, failed independent enumeration,
leakage or unmatched budgets. Stop after the three arms on two streams.
No tuning, extra training or closed exam.
