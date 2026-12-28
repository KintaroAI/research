# F00107 · Can a cheap selector assign practice?

**Planned 27 December 2026.** In [F102](../00102-flexible-routing/README.md),
Table 25 saved 37% of prefix forecasts at a cost below 0.002 bits per character
on average in each order. All weights were fixed. A poor choice during learning
also changes who gets practice. Does the saving hold when only the winner learns?

## One more pass on new passages

Start every policy at [F101](../00101-frozen-tree/README.md)'s final Tree after
4,096 updates. Use its four children with their AdamW moments and clocks,
seed 2701, orders SG and GS. Both orders run on GPU 1, RTX 4090. Keep
F102's tables and 25th percentile thresholds fixed. Rebuild them from F101's
first 3,072 training prefixes with parent choices and final 1,024 calibration
prefixes. Check them against F102. No new fitting.

Draw 2,560 new nonoverlapping 129-character excerpts per source, from
Gutenberg 100 on F101's grid and from distinct GPT-4 data03 stories at or
after record 60,000. Reject common 48-character runs against the F64 lineage,
F101, F102 and other selected passages, checking both spellings. Use stream
seed 2937. Shuffle 1,024 plain and 1,024 i/o-swapped passages per source
together, each base excerpt used once. Test both spellings of each of the
other 512 passages per source. Keep F64's two unchanged 256-excerpt end probes
for retention. The closed exam stays sealed.

- **Free** lets all four children compete on every excerpt.
- **Table** uses the lower-loss table's pair unless the gap is at or below
  F102's Table 25 cutoff, then invites all four.
- **Lag** keeps the same current preferred pair but uses the preceding
  excerpt's close-call flag to invite all four, starting closed. This breaks
  the timing on a shuffled stream while matching Table's total openings to
  within one without looking ahead. It is one control trajectory per order.

Use a fresh context each excerpt. Give the router just the first character
plus 32 observed targets. Choose the eligible child with least cumulative
loss on these targets, first index on ties. Forecast the next 96 before
updating the winner on all 128 as in F101 at learning rate 0.0001. No
labels or probes reach training. Count actual prefix candidates and the
winner's second pass. Rotate policy order over blocks of 128 updates.
Compare synchronized training time after the first block, with selector
and update included and frozen probe work excluded. Record storage.

## What would change our recommendation?

At 0, 128, 512, 1,024, 2,048 and 4,096 further updates, score all three
sets of weights using both Free and Table on identical passages. Lower
suffix loss in bits per character is better. For any test split write
L(training, evaluation). Decompose Table's excess over L(Free, Free) into

- **Training effect** · L(Table, Free) − L(Free, Free). This includes any
  changes to which child wins under the common four-way rule.
- **Access effect** · L(Table, Table) − L(Table, Free) on unchanged weights.

Show the other cross L(Free, Table) as well. Count different winners and
helpful or harmful access changes. Check practice counts and each spelling.
For the mean of the four balanced new conditions use exploratory 95% paired
bootstrap intervals at the end, resampling base passages within source and
keeping both spellings together, 4,000 draws with seed 2938. These only
measure variation across passages given the fitted learners.

**Prediction.** Table will preserve quality and reduce prefix forecasts.
I expect scheduling extra checks on this excerpt to beat Lag on the stream.
Require every check below separately in SG and GS. The quality margin
and maximum candidate count come from F102.

1. On all 4,096 pre-update continuations, Table's mean loss may exceed
   Free by at most 0.03 and must beat Lag strictly. Report these as
   separate tests of quality and timing.
2. At 4,096, both L(Table, Table) and L(Table, Free) must be within +0.03
   of L(Free, Free) on the mean new loss and on each old probe. On each
   old probe both must also stay within +0.03 of the original frozen F64
   pair. Report intermediate excursions. If Free itself misses the original
   reference, distinguish shared deterioration from the routing cost.
3. Use at most 3.2 Transformer prefix candidates per excerpt on training
   and on the new tests. Report measured time separately. Claim a training
   speedup only if the synchronized total falls in both orders and repeats.

Retain Table as a candidate for selective training only if all pass.
An unchanged training winner sequence makes the corresponding assignment
test inconclusive. Stop on input or state mismatch, leakage, nonfinite
scores or failed controls. No tuning, additional generation or trials on
other seeds. Reproduce from scratch and independently rescore the archives.
This test measures interference during continued mixed practice. It leaves
long absences, natural shifts and automatic growth open.
