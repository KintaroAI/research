# F568 · Preserve wide readings with a quarter of old key and value pairs

[F559](../00559-recsa-span/README.md) found a benefit from
opening the enclosing 32 positions at exactly the saved F552
Fixed addresses. Reading one in four positions saved .01761
bits per subword after interruptions. All 32 saved .02355.
Test whether assigning different positions to different heads
or selecting by value norm preserves more of this gain.

## Static assignment or local evidence

Keep all F559 histories, choices, virtual timing and baseline
Age4 reader states. The only change is which eight keys and
values each head receives from a 32-position opening. The new
rules select at indexing time on completed positions. Each of
the four heads in each of the four layers receives one pair
per chronological quartet with prior weight one. Each pair's
rotary position moves by the same amount as in F559 Full.
The original narrow fallback retains its exact eight positions.

Use zero-based head h and layer l, and offsets in 0 through 3.

* Spread picks offset (1 + h + l) mod 4. Each position has one
  head per layer. This is primary.
* Layer picks (1 + l) mod 4. This keeps the same total exposures
  per original position, but all four heads take it at once.
* Value picks the largest squared value norm in the quartet for
  this head and layer. Use the first position in a tie. Keys
  are RMS-normalized. Values have no such normalization.
* Shift picks the offset chosen for the neighboring quartet
  (quartet number XOR 1) by Value. This uses the same offsets
  in each 32-position span with their local association displaced.

Compare to F559 Stride, always offset one, and Full, all 32
with prior one quarter apiece. Keep exact key and value pairs
from the first 15,360 positions in a quarter-size cache per
policy. Retain every pair for the final 384 positions in the
bank, for the original 16- and 8-wide parents. Access only
the compact cache for reopening. Charge offset metadata, both
key and value storage and full prefill separately. This is an
experiment on the extra reopening cache at one block. Ordinary
Age4 states and stored locator embeddings still cost space.
No throughput or streaming update claim.

## Checks before comparison

Use the same open F543 stories and true preceding text. Bind the
F552 addresses and F559 outcomes. Verify F559 Full and Stride
scores from archive and all 786,432 openings, the short fallback,
chronological positions, prior mass and quartet coverage. Check
the actual cache against literal indexing on raw keys and values,
including deterministic ties and displaced offsets. Reproduce
the 64 pilot supplied-address test against Age4 and Wrong, at
least .10 bits better than both. Compare all new methods and
Age4 against separate dense-history single-question calls at all
128 offsets of a pilot triplet. Require maximum .25 absolute
logit difference, .002 mean absolute target cost error and
99.5% first-choice agreement per layout and method. Report drift.
Edit unseen suffixes, require unchanged earlier results and
verify F541 normalization and .05-bit protection to 2 × 10⁻¹¹.
Stop on failure. No training or closed exam.

## Decisions

Use protected savings in bits per predicted subword versus
Age4. Report raw savings too. Define source advantage as the
Interrupted saving minus the Removed saving. Each method
has a separate retention and safety test.

1. Require at least 80% of both Full's Interrupted saving and
   its source advantage. For each require a positive lower
   bound on the paired margin above 70% of Full.
2. Require mean extra cost versus Age4 of at most .001 on
   Intact and Removed, including upper bounds.
3. For attribution require .0005 additional Interrupted saving
   versus each of the matched control and Stride, each with
   a positive lower bound. The two contrasts of interest are
   Spread versus Layer and Value versus Shift.

Use 5,000 paired percentile draws by complete story triplet,
seed 5681. Point misses are negative, uncertainty alone
inconclusive. Show first choice gains and losses, harmed stories,
retrieved repeats and source effects. No new generalization
claim on this reused reporting panel. Reproduce in a fresh
process, independently verify geometry, compact controls, costs,
intervals and all decisions on CPU.
