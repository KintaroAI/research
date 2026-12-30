# F312 · Do short addresses preserve eight-way word grouping?

Use only the frozen archives from [F310](../00310-subword-breadth/README.md)
and [F286](../00286-subword-keyrate/README.md). No neural inference,
fitting, additional text, new seed search or closed exam. This is an
open test of word associations in eight named groups. It measures
ranking, including how much a smaller address changes the choices.

## Inputs and channels

Use the 48 original galleries of 16 stories. Each of the 768
queries has eight candidates on the opposite side. Only one has
another word in the query's group. Repeat separately with every
marker changed to “thing” on both sides. Use only the first two
views of the nine saved in F310. Use the projected search keys
for Adjacent, Protected, Next, Synopsis and Both. Subtract each
writer's own stored F310 center in FP64 and normalize the complete
512-vector. Verify the resulting Full comparisons against F310.
Use no group, position, source, readout or reference score to encode
a packet or decide a ranking.

Write both sides to files at **3, 12 and 48 bytes per snippet**.
Each side serves as both query and destination. After writing,
read just those bytes with the relevant fixed channel. No scales,
real-valued residuals, dense fallback or source-dependent lookup.

* **Fit** uses the matching F286 Next or Synopsis dictionaries only.
  Both studies must reference the same F284 archive. Use F310's
  centering on its own device outputs. Split each 256-wide slot
  into 1, 4 or 16 contiguous parts. Choose the nearest of 4,096
  FP16 vectors in each field by squared Euclidean distance in FP64,
  lowest ID on ties. Pack adjacent 12-bit choices little-endian.
  Lookup, concatenate and normalize before comparing by cosine.
  Each writer and rate has its own 4 MiB of tables. Both include
  training examples from synopsis data. These fields are search
  addresses, with no shared alphabet across writers or fields.
* **Sketch** applies F286's same random signs to all five writers.
  Reproduce the seed 2864 Gaussian 512 by 384 matrix rounded to
  FP32. Use the first 24, 96 or 384 columns with FP64 accumulation,
  zero positive, low bit first. Compare by cosine of ±1 decisions,
  equivalent to ranking by smallest Hamming distance.
* On the Fit bytes also score **Count**, the number of equal IDs
  in corresponding fields. For **Different**, drop the terms of
  cosine from matching fields and retain both full denominators.
  Count how often any field matches the target, only distractors
  or no candidate. Give the Count ceiling from these three groups
  with respective credits 1, 0 and 1/8. This diagnostic concerns
  literal overlap on this panel.

## Measures and decision

Rank each direction independently, splitting ties within 1e−9 of
the highest score. Use F310's 5,000 paired whole-gallery draws,
seed 3101, stratified by the two marker orientations. For each
channel report intact and neutral accuracy, 95% intervals, each
direction and family, tied queries and vote overlap with Full
(sum of minima across destinations). Count full-packet collisions
and largest packet share. Report physical file sizes separately
from shared tables, projection, centering and optional text storage.

Also report correct address **and** exact 16-ID return on intact
queries using F310's archived greedy readings of the separately
stored original roots. Count fractional ties on all 768 requests
and use the correct destination's readability. Compare with
uniform choices given the same reads. These roots cost another
1,024 bytes each. The original 16 IDs fit in 28 bytes. The address
on its own has no text decoder.

**Primary is Synopsis Fit at 48 bytes**, selected because it passed
F286 and the separate [F290](../00290-subword-neighbors/README.md)
animal test. Require every condition below.

1. At least 25% intact accuracy and a bootstrap lower bound above 12.5%.
2. Positive paired lower bounds over its own neutral panel and over
   Count on the same intact bytes.
3. A paired lower bound above −5 percentage points against the
   uncompressed Synopsis key on the same intact panel.

All other writers, rates and contrasts are secondary. Compare Fit
with Sketch at equal width. Require a positive paired lower bound
to call a gain. No multiple-testing adjustment. The gates concern
retained accuracy and can coexist with individual choices changing.
These galleries cannot establish general semantics or large-index
search performance.

## Qualification and verification

Bind both verified studies, code, source hashes, centers, projection
and six dictionaries. Check all original intact and neutral choices,
labels and exact returns before scoring compressed keys. Test a
known perfect gallery, a wrong pairing, ties and permuted field
indices. Check all 4,096 IDs, sign order, nearest ties and zero
dots. Verify serialization and deployment for each of the 21
channels on a small slice of real inputs before the full pass.
Require fresh replay from physical files and an independent CPU
audit of assignments, bit layouts, votes, returns, collisions,
paired draws and the gate. Stop as inconclusive on failed controls,
changed inputs, nonfinite values, failed verification or a command
over 20 minutes. A verified primary miss is a negative result.
