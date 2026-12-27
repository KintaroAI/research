# c/00036 · Can one success bit reveal a useful group of actions?

**Complete · 2026-12-27** · Source `c/00036` (`68e1ded3`) · [Plan](../tasks/00027-discover-groups.md) · [Learner](../dev/discover_groups.py) · [Reproduce](Makefile)

**All four hidden operations were recovered on both seeds.** Pooling
sequences that move every pixel the same way identified 8/8 groups at
256 trials per cue. Separate scores identified 6/8. Both finished with
all 3,072 transfer predictions correct. The final advantage for pooling
failed its test. The balanced explorer made the target particularly easy
to identify.

[Inspect the hidden window and try a swap](/home/user/data/research/column/exp_00036/001_discovery/comparison.html) · [Scores](/home/user/data/research/column/exp_00036/001_discovery/summary.json) · [Actions and votes](/home/user/data/research/column/exp_00036/001_discovery/evidence.json)

Choose cue **w** in the viewer. A is a clockwise quarter turn, B mirrors
left to right. AAA and BAB both turn the tile 90° counterclockwise. Either
sequence can earn a success. Their combined score wins by 256 trials per
cue. The strongest single string then is AAAA, which leaves the board
unchanged. The scores for AAA and BAB count different evidence.

## What the learner knows

[Column 35](../00035-balanced-groups/README.md) passed both seeds on both
orders of two supplied groups. Here the only inherited computations are
the original [C33](../00033-frozen-tiles/README.md) frozen 6×6 pixel links
and the mark reader C. These small deterministic modules can compose
exactly. No weights, old routes or boundaries are fitted during this test.

A scripted explorer tries six A or B actions on an asymmetric marked tile
then asks C for a button. For each cue the learner gets its action sequence
and a single bit indicating whether that button was correct. It receives no
target tile, list of groups, start or length. The simulator constructs the
correct answer by replacing a hidden part of that sequence with the cue's
intended operation and executing the whole sequence. The replacement can
occur anywhere. Only the simulator knows which actions it replaced.

Each of the 64 strings occurs 20 times per cue, shuffled. Every placement is
equally frequent for each string. Cues share layouts and actions. The
mapping on seed 0 was u → AAB, v → AB, w → AAA and q → BA. Seed 1 happened
to exchange only v and q. There were 320 positive bits per cue in either seed.

## Discover and test

After each answer, count all 21 contiguous windows, including overlaps.
For each cue keep the sum of each candidate's count, its squared count and
its count multiplied by the bit. Compute Pearson correlation with success
over all trials so far, treating earlier absences as zeros. Zero variance
scores zero. Highest wins, then shorter length and alphabetical order.

- **Pooled** composes the learned copy links. Within a length it adds counts
  for strings with identical source indices at all 36 output pixels. This
  requires access to the learned links. It uses no rotation labels.
- **Separate** keeps each observed string distinct. **Pairs** restricts
  that search to five windows of length two.
- **Shuffled** reassigns successes offline within a cue before pooled
  scoring. **Constant** always chooses AB. **Given** knows the answer.

Each cell below counts correct effects **and lengths** out of four. Only
1,280 decides the outcome. Earlier scores are observations of the same run.

| Trials per cue | Pooled 0 / 1 | Separate 0 / 1 | Pairs 0 / 1 | Shuffled 0 / 1 |
|---|---:|---:|---:|---:|
| 64 | 3 / 3 | 2 / 3 | 1 / 2 | 0 / 0 |
| 256 | 4 / 4 | 3 / 3 | 2 / 2 | 0 / 0 |
| 640 | 4 / 4 | 3 / 3 | 2 / 2 | 0 / 0 |
| 1,280 | 4 / 4 | 4 / 4 | 2 / 2 | 0 / 0 |

Every final pooled winner was unique. Correlations reached 0.5000 for
the triples and 0.3055 for the pairs. Separate tied AAB with BAA, which
are equivalent. The earlier pooling gain came entirely from cue w at
256 and 640. At 64 the two methods had different winners across seeds.

## Reuse on new layouts

Freeze one compiled 36-link map per cue. Test the map by itself with the
reader (gC), after reflection (BgC) and before rotation (gAC). Each seed
uses 192 new tiles at the 24 mark positions off both diagonals. There
are 384 distinct test tiles, reused across cues, contexts and controls.

| Final rule | Seed 0, both new positions | Seed 1, both new positions | Combined |
|---|---:|---:|---:|
| Pooled | 1,536 | 1,536 | 100% |
| Separate | 1,536 | 1,536 | 100% |
| Pairs | 768 | 768 | 50% |
| Shuffled | 0 | 384 | 12.5% |
| Constant | 384 | 384 | 25% |
| Given | 1,536 | 1,536 | 100% |

Pooled also reproduced all 1,536 isolated answers and every intermediate
group output. Replacing the output with that from the next tile redirected
all 4,608 answers to the donor across the three contexts. Shuffled chose
AAAB for BA once. That gives the correct transformation with a different
length, explaining its 384 correct transfer answers despite 0/4 above.

## Limits and cost

**The balanced schedule explains the strong endpoint.** Since all operations
are invertible and the mark distinguishes all eight symmetries, a trial
succeeds exactly when its hidden window has the intended effect. For any
six-action string, the final fraction of successes equals the count of
matching windows divided by the number of possible starts. The pooled
target score therefore has the strongest possible correlation among
features of that string, up to ties. This establishes recovery in a
controlled setting. It leaves open uneven exploration, approximate
equivalence, noisy outcomes and discovering which actions to try.

Per seed the shared exploration history costs 5,120 trials × seven calls
including C. The unrestricted methods count 107,520 windows each. By
the end there are 126 distinct strings per cue, 22 groups by effect and
length, or four pairs. Pooled still caches a mapping for each string.
Each deployed map makes a single tile lookup, followed or preceded by
one extra operation on the longer tests, plus C. The controls use the
same number of deployed calls. Compiling these permutations is exact.
There is no demonstrated runtime gain for general networks.

Run `make run verify OUT=/tmp/c36-fresh` with a fresh path and the original
C33 and C35 archives. CPU Python 3.12.3 and NumPy 2.4.2. Four unit tests
passed. The [independent audit](../dev/verify_discover_groups.py) recomputed
all 10,240 success bits, 128 checkpoint selections and all predictions from
geometry, using exact fractions for rankings. It excluded overlapping
layouts up to symmetry within and across stages. The repeat reproduced the
full archive byte for byte. Chromium checked 288 viewer states at each of
three widths. The closed exam remained sealed.

**Next proposal.** Keep the number of trials fixed and sample action
strings and placements independently with replacement. Compare the
same controls at all four checkpoints before introducing feedback noise.
