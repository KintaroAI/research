# 00062 · Does the detector stay quiet when stories transfer?

**2026-12-27** · [F00075](../00075-transfer-alarm/README.md)

[F00068](../00068-third-text/README.md) found useful transfer from GPT-4
TinyStories (G) to GPT-3.5 TinyStories (H) using an existing story
learner. [F00074](../00074-swapped-vowels/README.md) uses the same H
passages with lowercase a and e exchanged (X). Would the unchanged
[F00071](../00071-persistent-change/README.md) detector distinguish
these inputs? An alarm on X tests sensitivity to a spelling conflict.
The separate neural experiments must establish whether sharing harms an
earlier skill.

## Freeze the rule

Load F00071's chosen **All** detector unchanged. It compares recent and
older successor distributions for the 27 characters. Use its exact 64-row
window, all older counts, calibration at 1.5 times the maximum score on
rows 513–1,024 and 32 uninterrupted crossings. The first confirmation
latches after the current excerpt. Retain the full trace for diagnostics.
There is no fallback to another rule, knowledge of the switch, source ID,
text replay, training, exam or probe input.

## Matched streams

Each life starts fresh on 6,144 training excerpts of G or H, followed by
6,144 further excerpts. Reuse a completed prefix only by copying all
causal state. Each excerpt has 128 targets and one preceding character.
The detector sees one known source before the test. It does not have
the full learner history of F00068.

For each order measure the following six cases.

- G → H must stay silent throughout. G → X must signal the spelling
  change. Use exactly the same H excerpts in both, exchanging a and e
  in all 129 positions of X. Verify reversal. Preserve F00068's original
  training slices including any natural repeated phrases between sources.
- H → G must stay silent. This direction tests generalization of the
  assumption that related sources should share. F00068 directly tested
  the other direction.
- G → later G and H → later H must stay silent. H → later X must signal.
  Use a disjoint continuation for both later H conditions. The only
  difference between those two suffixes is the spelling.

Use document order, the original shuffles (seeds 2702 for G and 2703
for H) and one fresh shuffle pair (3002, 3003). Use the corresponding
seed plus 10 for each later same-source slice. Verify F00068's H
permutation and F00071's available G orders and input scores. Run all
cases. The order of the 6,144 G → H continuation rows at seed 2703
must match the training order in F00068.

For each source also test **order drift** using the same fresh suffix.
After an ordered prefix shuffle the suffix with its original later-slice
seed (2712 for G and 2713 for H). After a shuffled prefix use the
ordered suffix. Silence is the target in all six additional stress cases.
Report these separately to distinguish an ordering effect from ordinary
continuation.

## Separate passages

Use only F00033's training partition of the first 5,000 data03 records.
Normalization and row stride are unchanged. Take the original first 6,144
excerpts for each prefix. Start the later material at original G row
8,193 and H row 6,273 to leave a gap. The preflight length and overlap
check found repeated 128-character spans between early and later H.
Use F00033's existing block exclusion procedure to remove such matches
against the source's prefix, checking new seams, until there are 6,144
full rows. Check disjoint 128-character spans again **before the vowel
swap**. Preserve order among retained blocks. Save removals and hashes.
The later G start is beyond the shifted G control in F00071.

## Gates and checks

All streams require silence through 6,144. An X case requires the
first confirmed run to begin on the changed source and finish by new
row 128, including the whole 32-row wait. Report later alarms as misses.
A quiet case requires no alarm for the entire 12,288 rows, including
the late portion where the cumulative reference changes. Separate the
first 128 rows from later outcomes. Report the longest false run and
score margin, any pre-change, mixed or late confirmations and the number
of subsequent rows with a chance to benefit.

Require all 18 matched cases to support the proposed distinction. Any
order-drift failure blocks recommending this detector as a general
allocation trigger. Even success cannot show that a new model is useful.
No tuning or neural training follows from this test alone.

Run on CPU with up to three threads. Require a complete exact repeat.
Independently verify normalized text, decontamination, row permutations,
swapping, scores by the prefix entropy identity and timing by reconstructed
crossings. Require agreement within 1e-7 for distances and exact decisions,
stopping on any discrepancy. Archive full trajectories, control evidence,
an offline viewer, report and checksums.
