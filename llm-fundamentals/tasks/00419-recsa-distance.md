# F431 · Does a long prefill preserve a distant name?

Use the unmodified [F420](../00420-recsa-adapt/README.md) Dense
and Learned checkpoints at step 800. Use FlashAttention and the
[F423](../00423-recsa-kernel/README.md) fused inference kernel.
Use the same rotary base extended to the actual length. No weight
updates or tuned positional scaling. Keep all 512 questions for
the 1,024-position check. For longer contexts take 32, 32 and 64
pairs from F258's three bands by seed 4311 without replacement.

At 4,096, 16,384 and 65,536 positions insert the same continuous
TinyStories training stream before the whole original example
(Lead) or near the middle of the interval from the earlier edited
name to the answer (Gap). Prefer the nearest sentence end inside
the interval, fall back to the middle. Fix each filler per pair
across swaps, placements and readers and nest the lengths. Allow
other mentions in the filler. Use disjoint filler offsets across
pairs. No tags, clues or retrieval labels. Score at the preceding
position. Keep the identical trailing answer placeholder in the
batch and check for leakage. The final 1,024 IDs in Gap are
identical within each pair, so a recent-only reader can never
solve a complete pair. Interruptions create artificial text and
may break a sentence or a subword.

Count strict wins in both directions, mean and median change in
name preference, and how often a head at the query opens the name's
own group. Requiring both edits to win avoids credit for a default
name. Treat opening a group as an opportunity, not proof of use.
Primary test for each reader is at 65,536. Require at least half
its original strict wins in Gap and at least 80% in Lead. Report
paired changes with 5,000 paired story draws, seed 4312. For a
comparison favoring either reader require an advantage of at least
ten percentage points on Gap with a positive lower 95% paired
percentile bound and at most five points worse on Lead. Other
lengths are descriptive.

Before admission verify artifact identities, exact swap structure,
answer isolation, nesting, placements, tail and recent-only
controls. Reproduce F420 within five paired decisions per arm on
all 512. Change the trailing answer in a sample. Require no logit
effect and agreement between traced and plain fused inference.
Test threshold cases. Stop for nonfinite scores, failed checks,
allocation failure or deadline. Replay in another process and
independently recount raw scores, addresses and decisions on CPU.
