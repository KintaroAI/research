# F359 · Reconstruct a scrambled story from four summary vectors

[F354](../00354-subword-relative/README.md) compared the two direction
requests on real neighbors. Try a harder task on different open
examples. After summarization can we put four fragments in order?
Measure local clues separately from evidence about longer events.

## Four unlabeled pieces

Use F348's 8,192 report windows of 224 IDs from different stories.
The set has been used for retrieval but never for the F344 direction
test or prediction training. Keep original F348 pilot stories out.
Use IDs 33–96 for the contiguous case. In a second case leave 16 IDs
between consecutive pieces and take [33,48], [65,80], [97,112],
[129,144]. These are one-based positions within the same window.
In a third case use the first 16 IDs after each of the first four
sentence breaks followed by at least 16 IDs before the next break.
Define a break as a subword ending in a period, exclamation or question
mark followed by a space and an uppercase ASCII letter. Retain only
stories with four such pieces. Report counts. Treat this last comparison
as descriptive and omit below 256 eligible stories.

Permute pieces independently per story with PCG64 seed 3591. Do not
supply their position, time, other story text or any true token boundary
to the scoring rules. Each student and teacher encodes individual
16-ID rows independently with the same FP16 truncation as F354.
Freeze the mean and scaling of teacher target coordinates on F257
validation, using the first 4,096 disjoint 16-ID spans without labels.
Keep the student and teacher distinct. Also evaluate using only student
messages at both ends, with the same scaling recipe on student outputs.
This avoids requiring a second stored message from the moving teacher.

## Choose the best ordering without fitting

For candidate pieces i and j with normalized predicted past and future
vectors b and f and normalized target y, set the score of the directed
edge i → j to f(i) · y(j) + b(j) · y(i). Maximize the total over the
three directed edges in an ordering. Consider all 24 orders in shuffled
coordinates. Rank ties by the first permuted index sequence in
lexicographic order. Report how many cases have tied maxima.
Also report a direction-only diagnostic that replaces f with f − b
and b with b − f. Unlike the two-candidate assignment, this removes a
shared score that can help identify adjacency.

Use **Ordered** with the teacher as primary. Compare with Coin, Mixed,
Sibling, Split and Noise under both rules. Include three controls.
Replace Ordered's student predictions with those from the next story
while keeping targets fixed. Use the mean prediction per direction from
the validation set as a target-only score. Finally compare raw target
cosine similarity, which cannot tell an order from its reverse.
For each method count the fraction of stories entirely correct,
correctly oriented edges out of three, correct pairwise precedence out
of six, and exact up to reversal. Uniform expectations are 1/24, 1/4,
1/2 and 1/12. Count recovery for a given item at the correct first
and last position. Score exact reproduction of each standalone
16-ID student fragment from its stored bytes as a check on the message.

## Decide before scoring

For the contiguous case require at least 20% exact, 40% directed edges
and at least 95% exact 16-ID reads. Require positive paired lower
bounds on exact order against Coin, the displaced predictions, the mean
control and raw similarity. Use 5,000 resamples by story, PCG64 seed
3592. Apply the same thresholds separately with gaps and complete
sentence starts. A point miss is negative and an interval miss alone
is inconclusive. Keep the secondary conditions out of the primary rule.
No claim of language understanding from sequence reconstruction.

## Qualification

Check F348 and F354 identities, passage and pilot separation,
permutation balance, teacher and student frozen forecasts, request
sign and shape. Match original F354 direction measurements before
changing normalization. Test exact, reversed and tied cases, displaced
pairs, invariance to the other fragments and random input
permutations on synthetic examples. Confirm no mutation of the
checkpoints. Rerun from the models and independently rescore archived
edge scores and permutations on CPU. Reject incorrect setup, nonfinite
data or more than 90 minutes per stage. No updates or closed exam.
