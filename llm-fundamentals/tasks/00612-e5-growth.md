# F624 · Does a growing memory retain old passages at logarithmic cost?

One CPU comparison, 55 minute cap. Use only frozen open inputs. No training.
[F623](../00623-e5-budget/README.md) scored every octet and needed a full
reorder. [F613](../00613-e5-tree/README.md) retained 88% of the long
scan's complete successes after building a similarity tree offline.

## Precommitted comparison

Append normalized E5-base-v2 vectors in a single stream. Keep at most 31
unpaired roots at each height. When the 32nd arrives, close a branch
joining the oldest waiting root to its closest cosine neighbor in that
buffer (Near) or the second oldest (Time). Tie by arrival. Store a
normalized float32 sum, the two child addresses and earliest original
position. Carry the new parent one level higher. Keep all closed nodes
immutable. Search all pending roots at a height along with children
selected from one level higher. Keep the best 32 nodes at heights three
and up, 16 at heights two and one as in F623 Late, then the best four
distinct original window IDs. Tie by earliest original position.
No scores across unequal depths, no full reorder and no label access.

At fixed dimension and vertex budget the tree gets at most 95 query
comparisons per height. Query depths and the worst insertion must be
bounded by floor(log2 N)+1. At most 31 neighbor comparisons per merge,
less than N total merges and less than 2N stored vectors. Use bounded
blocks, without copying prior windows on append. Measure actual counts
and cached CPU time including update tails. Charge raw storage and report
any allocator slack. Flat scores every visible original. Audit scans
stay outside measured work. Do not equate comparison counts with latency.

## Mixed inputs and endpoints

Freeze a single permutation seed 624. Index **windows**, using unique
WordPiece hashes from frozen F619 SQuAD and F615 MuSiQue and LongMemEval.
No repetition to reach 131,072. Place 192 SQuAD test positions chosen by
default_rng(624).permutation(2654)[:192] in the first 1,024 entries.
Use all 638 aligned questions across 43 articles as the primary old-memory
panel. Use separate RNG seed 624 to choose 64/32/32 MuSiQue cases at
2/3/4 hops from sorted IDs with one window per support paragraph. There
are 242 distinct gold windows. Shuffle these with the SQuAD targets and
590 conversation windows. At each doubling add 192 SQuAD and 192 MuSiQue
windows per 1,024 entries and fill with conversations. Reserve 24 other
SQuAD test positions per doubling as a newer-window diagnostic, using one
cue per position at the end. No gold addresses or cues during indexing.

At 1,024 through 131,072 (eight powers of two) report all and any evidence
at four, exact successes retained, new successes, first pruning errors and
work. MuSiQue and the newer windows are descriptive. This is a constructed
archive without the original candidate pools. No answer-quality claims.

Primary success needs at least 90% of flat old SQuAD hits retained at
131,072 below half its query comparisons. Require at least 100 distinct
flat-hit target windows there or call retention inconclusive. Report
paired differences by resampling whole articles 20,000 times with seed
624. Require a positive lower 95% bound for a Near advantage over Time.
Report storage, actual search depth and update costs for both approaches.
Preserve a failed result. Do not widen or retune after inspecting it.

## Qualification

Pin caches, source files, panel hashes, visibility and target counts.
Every group must score perfectly with supplied evidence and fail with one
required window removed. On the first 1,024 windows, use the first question
for each primary target and require flat top-four hits of at least 80%
and at most 5% on a one-position rotation of those distinct targets.
Check recovery of a planted passage and sensitivity to a damaged route,
full opening on real and tied inputs, incomplete prefixes across powers
of two and carry boundaries, root coverage, causal prefix replay, work
accounting and byte-identical closed nodes. Require unit norms within
1e-5. Stop for broken controls or unauthorized scans, and requalify on
any material change. Replay search independently, compare to full
opening at the endpoint and check earlier snapshots after further writes.
Closed exam sealed.

## Correction before either tree was evaluated

The initial preflight in lab scale624 stopped at 190/192 intact and
69/192 rotated. Articles are contiguous in the question file. Moving
one slot left 149/192 targets in the original article, so this did
not test an unrelated cue. Preserve the failed control and reproduce
all three counts. No tree scores had been collected.

For the revised instrument, sort distinct target positions by article,
then by original question row. Pair each cue with the target **half
a list away**. Require 192 distinct targets and zero same-article pairs.
Also test every cross-article assignment to guard against a lucky shift.
Both the half-rotation and the mean over all cross-article pairs must
meet the original 5% ceiling. Preserve the 80% intact floor, the exact
panel, all work limits and decisions. Independently recompute the
control by full sorting. Requalify all gates in a new output directory
and keep the original time limit across the two setups.
