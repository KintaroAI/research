# F557 · Does choosing better passages need more stored vectors?

[F551](../00551-recsa-finalists/README.md) and
[F553](../00553-recsa-streamrank/README.md) improved prediction
by using [F548](../00548-recsa-admitted/README.md)'s frozen Found
to rerank 16 candidates. Its features require the two halves of
each passage as well as the original folded key. Can we recover
that advantage by encoding just the 16 finalists on demand?
Measure full forecast time including [F550](../00550-recsa-fastpost/README.md)'s
compiled search. Keep the closed exam sealed.

## Keep the evidence and the decision fixed

Use the RareKeys banks from F478 and F542. Two banks of 49,152
passages per panel. For each of 3,072 stories store 128 subwords,
skip 96, observe 96 and score the next 32, revealing each truth
after prediction. Both the matching and missing banks are scored.
The resumption time is supplied. No new training.

Use the same F370 query and stored folded keys, F550 native index,
ordered shortlist and readers. Check the full ordered posting search,
scores and work for every lookup. Compare the following choices.

* **Original** reads the lexical winner and the strongest raw folded
  key among the next 15.
* **Exact** takes two by FP64 cosine on the same 16 folded keys.
* **Cached** keeps both FP16 half keys for each passage in the bank,
  an extra 24 MiB. Compute the four cosine and 16 exact term features
  on the visible query and the 16 selected passages only. Rank with
  the frozen FoundCombine checkpoint at step 3,072.
* **Recomputed** uses the same Found comparison. Load the 16 passages
  and encode both halves of each with F370 every time. Retain only
  the shared folded keys between calls. No sharing across questions.

Each Found path uses F548 training normalization and the original
705 parameters. Ties in Exact and Found go to the earlier shortlist
slot. Readers receive only the original pair inputs. Compare Shared
and Pointer. Include Recent alone as a reference. Keep labels,
answers, story identity and ranking outcomes outside the selector.

## Decision and accounting

**Primary** is Recomputed with Shared against Exact with Shared.
On both panels require unchanged Found choices and forecasts, no
extra persistent half keys, and median paired total time at most
1.25 times Exact. A valid timing miss is negative. Any changed
selection, score mismatch or broken timing blocks the claim.
Report Cached, Original and Pointer separately. The archival
prediction gains apply only if the respective routes and forecasts
are preserved.

Use the identical 64 questions per bank as F550, sampled without
replacement with seeds 5461 and 5501 respectively. Warm all paths
and rotate all nine methods over nine rounds. Verify exclusive
GPU compute at round boundaries on the 4090. Include live F370
query encoding, single-threaded posting search, shortlist gathering,
all features, ranking, transfers, selection and complete downstream
scoring of 32 true answers under synchronized timing. Report search,
ranking, reader and total time separately and median paired ratios.
Exclude construction, compilation and loading. Report persistent
per-bank storage, transient candidate payloads and added F370
positions separately. This tests batched throughput at a fixed bank
size and a supplied interruption.

## Qualification and verification

Before admission check 32 actual queries on each bank. Verify the
frozen hashes, key reconstruction, ordered candidates and use of
both half encodings. Require matching Found features from stored
and on-demand halves, and unchanged candidate choices and forecast
costs compared with F551 and F553. Check that changing visible
candidate text changes interaction features, changing future targets
leaves the initial prediction unchanged and boundary tie and time
tests pass.

Rebuild and compare all 12,288 lookups, all 16-slot lists, both
chosen IDs and per-target costs of Shared and Pointer for Original,
Exact and Found with the archive. Also compare every recomputed
half and all decision inputs against Cached. Use a tolerance of
2 × 10⁻¹¹ bits for rounding in forecast comparisons. Verify every
timed selection and cost. In a fresh process reproduce the choices
and forecasts, reuse measured times and audit ranking, references,
storage, timing arithmetic and decisions independently on CPU.
