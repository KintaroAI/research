# F505 · Exact recent attention with a logarithmic set of older groups

[F492](../00492-recsa-tail/README.md) found that local readers
trained at 4K still predict words at 65K. Initial [F503](../00503-recsa-position/README.md)
results found simple rotary frequency changes insufficient for
the frozen dense model. Try reducing old detail as well as bounding
the distance and total weight of old summaries. Can we keep both
the forecast and the actual short-range name decisions of Dense
in a long stream without training? Does the older information
help over the same weights with only local attention?

## One sparse path

Freeze F435 DenseLong and all projections. Every layer operates
on blocks of 128. Each query attends exactly to the previous
block and the visible part of its own block. Use ordinary rotated
queries and keys. End the exact history with the current word.
Build a tree of **completed** earlier blocks. Each block has
16 chronological groups, initially means over eight adjacent
already-rotated keys and unrotated values. The parent concatenates
two children's 16 groups each, then averages adjacent pairs to get
16 again. Store only aligned complete nodes. Build each node once.
Only use keys and values from history before the preceding block.

For query block j, partition the j−1 older blocks (zero at the
beginning) in descending powers of two, starting at the oldest.
This yields at most one node of each size. Show all its 16 means.
No global scan, no content-based opening and no quadratic score
matrix. Every query in the block shares a list of keys and values
but gets its own attention weights. Use a single softmax including
all visible groups and exact words. Report actual valid and padded
positions. The reference implementation may store redundant
intermediate arrays. This is a test of quality and work counts.

## Separate two effects

Use Local as the control with no older groups. In Raw, add the log
of the number of original words represented by each group, keeping
original positions. Vary two factors in a factorial comparison.
Keep the local keys, queries and mask unchanged in every arm.

1. **Bound**. For each summary, if its center is more than
   3,840 places before this query block starts, rotate its mean
   forward by the excess. Preserve phase differences inside the
   group. Use age at block start and a fractional center. This is
   an operation on the read copy. The stored means never change.
2. **Cap**. When the older groups represent more than 3,840
   positions total, multiply all their multiplicities by the
   same fraction so that their sum is 3,840. This caps the
   weight assigned before observing the dot products.
3. **Both**. Use Bound and Cap together. This is primary.

## Decisions

Use F492's 28 ordinary 16K histories with the same final 512
predictions each. Use F503's 128 16K names with the extra
material before or between mentions. With BF16 projections
compare every method on exactly the same inputs. Use the 4K
resets and F435 intact 4K strict preferences as references.
These are open data on one frozen reader. Check at 65K using
every fourth F492 endpoint and the matching resets as a
secondary ordinary forecast test.

* Practical preservation requires upper 95% bounds below .03
  additional bits and .005 additional error per subword against
  reset at 16K and at least 90% **intersection** with the original
  4K intact wins. Report each guard and total wins separately.
* For evidence of useful remote information require five more
  intact pairs than Local, a positive paired lower bound on that
  difference and an upper cost penalty under .01 bits against
  Local. Call this an improvement over this particular local
  implementation only. All intact cues fit within the maximum
  four-layer receptive field. Separately require five interrupted
  wins with positive paired lower bound for a distant recall claim.
* Score each arm independently. Point misses are negative. A miss
  on precision alone is inconclusive. Use 5,000 paired percentile
  resamples of complete windows or stories with seed 5051.
  Report changed first choices, whole vocabulary name wins and
  all costs, including an exploratory comparison of the factors.

## Stop and verify

Bind F435, F480, F492 and F503 and match the original dense
forecasts at 4K. Check membership and causal coverage of every
prefix at both lengths. Compare against an independent literal
implementation including a phase shift and a constant-key
multiplicity limit, an explicit local mask, and future edits.
Stop on a broken control or nonfinite forecast. Repeat in a new
process and recount all coverage, targets and decisions on CPU.
