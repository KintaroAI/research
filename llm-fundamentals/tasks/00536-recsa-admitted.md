# F548 · Did inserting the target teach the wrong comparison?

[F545](../00545-recsa-interaction/README.md) trained on 15 strong
other passages with the true source always added. The combined
scorer put the source first only twice on Rare, against 927 with
cosine. A poor match might itself have identified the inserted
record. Does training only where search actually found the answer
remove that incentive? Separate recovery from evidence of beating
a simple rule. Use the existing open development panels. No reader
test, new search policy or closed data.

## Change which training questions qualify

Keep [F540](../00540-recsa-canopy/README.md)'s 49,152 training
windows and 6,144 separate validation windows. Each gives a
128-token record, 96 hidden tokens and a 96-token query. Use all
records in each split as that split's bank. Before touching any
answer labels, rank all bank entries, **including** the question's
own source, by F545's FP32 mining score on F370 vectors. This is a
unit query against a folded key retaining its magnitude. Preserve
this convention for mining to isolate source insertion. Keep 16,
record the next score and report ties at the boundary.

* **Found** keeps questions with the true source in these 16.
  Omit exact ties at the cutoff to avoid ambiguous membership.
  Confirm these sets exactly equal F545's original candidates for
  those questions. Use its frozen 20 features in its already
  randomized order. At fit time competitors never get added,
  removed or replaced to protect the answer.
* **Forced** takes exactly as many distinct training questions
  uniformly without replacement from the original F545 fit, seed
  5481. Include the original target even where its score was
  lower than all 15 competitors. Report overlap of training
  questions with Found. Keep the full archived F545 model as a
  third reference.

This design changes question difficulty and which questions can
teach the model. A seemingly matched control on the *same*
qualifying questions would be exactly Found, since insertion
leaves those sets unchanged. Check how often the true source has
the lowest mining score or lowest cosine. Check whether the
trained models pick the lowest four cosines on transfer.

## Matched fits

In each arm fit F545 Combine (all 20 features), Signal (four
key features) and Words (16 exact word features). No rank, slot,
record address, availability flag or metadata as a feature.
Standardize on that arm's training rows only. Use the same
initialization per feature set, seed 5453, 32 GELU hidden units,
cross entropy on 16 shared scores, AdamW with .01 decay and
gradient norm cap one. Keep F545's 3,072 updates of 256 rows,
peak .003 after 96 warmup updates and cosine decay to .0003.
Use identical cycles through shuffled row indices for both arms
(seed 5452), ending after 786,432 examples. Measure training
and both validation sets separately. Save steps 0, 192, 768,
1,536 and 3,072. Select minimum post-initial validation loss
on the same **Found** validation set in both arms. Also report
terminal Combine and Signal rankings to control for checkpoint
choice. Stop on nonfinite values or if Combine at 768 exceeds
uniform plus .05 on its own validation distribution. Poor
key-only performance is informative for this test.

## Fixed deployment comparisons

Reproduce all F545 scores on the original 16 Fold and 16 Rare
candidates of both F478 banks, including RareKeys and the
original Fold ordering. Compute the exact FP64 cosine from
the original folded vectors on precisely those candidates.
Keep F545's FP32 cosine, Overlap, Words and exchanged-question
controls. Exchange replaces only the word interactions,
keeping the key features. Reprice every candidate without
source labels. Break ties by original slot. Preserve all
rankings, including missing cases, count first, top two, eight
and 16 hits among 3,072 supported questions. Count all queries
for the lower-quartile diagnostics. Charge training mining
and extra record reads separately.

**Primary shortcut test.** On Rare, Found Combine must add 700
first hits and 800 two-slot hits over matched Forced Combine,
with positive paired lower bounds. Require at least 90% of
exact cosine's first and two-slot hits there. Also require at
least a 50 percentage point reduction in selecting from the
bottom four cosines among Rare queries, and no loss over 30
first hits versus Forced on Fold. These are recovery criteria
chosen after seeing F545.

**Usefulness.** On each panel separately require 30 additional
first and two-slot hits against exact cosine with positive lower
bounds on both. Also apply F545's original deployment tests.
Report effects against Forced, differences in checkpoint choice,
and the key-only and word-only behavior. Use the original 5,000
paired resamples, seed 5454, stratified by shard. Point misses
are negative, bound-only misses inconclusive. One training seed.
Address comparisons do not establish next-token gains.

## Checks

Bind verified F545, F540, F478 and the original inputs. Verify
training and validation separation and no test overlap. Require
at least 10,000 eligible fits and 1,000 eligible validation rows.
Check real top-16 membership against a separate FP64 search with
a numerical tolerance for borderline scores. Confirm exchange,
feature identity, slot equivariance, balanced schedules, genuine
parameter updates, archived scores and all decision boundaries.
Replay checkpoints and held-out rankings in a fresh process and
independently audit candidate qualification, features, scoring,
costs and intervals on CPU. No test-directed adjustment.
