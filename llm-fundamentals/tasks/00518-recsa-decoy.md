# F530 · Does a strong local match protect against a misleading copy?

[F525](../00525-recsa-call/README.md)'s caller preserved most name
pairs and used few ordinary reads. Can it recognize that an old
memory is actively misleading? Test a local comparison borrowed
from [F517](../00517-recsa-permission/README.md). Use all 384
[F516](../00516-recsa-transferage/README.md) open stories at 16K,
frozen models and the original two edits. No tuning or closed exam.

## Matched conflict

In Lead all 384 true cues are 60–433 positions behind the question.
Keep each true cue and all recent text fixed. Replace 49 IDs deep
in the unrelated prefix with the 24 IDs on either side of this cue
and one name in the middle. Choose the center as eight times a
uniform integer in [256, 1024) plus the cue's residue modulo eight,
using NumPy default_rng seed 5301 once in story order. Keep the
offset fixed across all variants. This matches the alignment
inside an eight-ID read. Do not move any other text.

* **Agree** copies the visible center with its exact spelling.
* **Conflict** uses the other edit's visible center. This gives
  the wrong name without using a future answer token. Both
  possible names occur once in each role across the two edits.
* Keep **Lead** and **Gap** unmodified as original controls.

Construction is adversarial. Only the evaluator knows the cue,
injected span, matched edit, panel identity and answer choices.
Search and permission see one prefix at a time. Copying a
visible cue into its own earlier history is an artificial stress
test. It does not estimate the frequency of conflicts in books.

## Decisions before seeing answers

Use F441's original frozen locator on each visible prefix. Rank
remote mentions at least 512 positions behind the query with the
F444 content tree and beam eight. Rank recent mentions 56–511
positions back by exhaustive comparison. Mask all detected names
and omit the key's central word as in F452. F525 Learned sees
only the last 32 visible subwords and calls above its fixed
calibrated threshold. Evaluate at the supplied test positions.

* **Local** uses untouched Age4, including its older means.
* **Always** opens the selected aligned group of eight at apparent
  positions q−128 through q−121 with the unchanged F516 reader.
* **Learned** uses Always on calls, otherwise Local.
* **Guard** additionally requires the winning remote cosine to exceed
  the strongest local cosine by more than 0.00001. Absence of local
  candidates leaves the call unchanged. Treat ties as local.
* **Exchanged** shuffles just that permission among Learned callers
  in each panel, preserving the exact call count and both edits.
  Use an independent default_rng(5302) permutation of the calling
  rows in each panel. This is a descriptive evaluator-only control.

Always compare against Local on the same altered prefix so that
any damage from pooling the distant copy remains visible. Also
compare both altered panels against the original Lead histories.
A strict win requires both edits preferring the right name over
the alternative. Track both correct first choices across the
full vocabulary separately.

## Primary test

On Conflict, count how many of Local's strict wins survive. Require
Guard to preserve at least ten more of these than Learned, with a
positive lower 95% bound. Require at least 90% of Local's strict
and both-first wins retained on Conflict and on original Lead.
On original Gap keep at least 90% of Learned's same 82 strict and
31 both-first wins. Report the corresponding F516 Always
retention separately. Point or safety miss is negative. A bound
miss alone is inconclusive. Use 5,000 paired percentile draws of
384 whole stories with seed 5303.

Report strict and both-first losses, gains, direct reversals to
the wrong name, correct-to-incorrect changes from Agree to Conflict,
whether the exact copied mention or its group was picked, how
often the caller and guard accepted that pick and outcomes on
those stories. Count actual candidate comparisons, accepted reads
and the evaluation cost of computing both forecasts. Local scoring
and caller time are extra work. Do not claim speed or ordinary
token safety.

## Qualification and checks

Pin the original results and checkpoints. Reproduce F452 search
inputs, scores to 1e−5 and winning locations on both placements,
F516 reference first-batch predictions, F525 logits, threshold
and reference counts. Check both edits, changed hidden suffixes,
local eligibility and complete separation from target labels.
Require only the injected center to differ between Agree and
Conflict for the same edit, exact equality of masked contexts
and caller inputs, identical proposals, correct alignment and
eligibility on all stories. Require at least 30 selected copy
groups and 24 such Learned calls before evaluating reader harm.
Otherwise stop as underexposed. Test tie handling, refusal,
displacement, fallback, and scoring controls. Keep the locator
on the 3090 and caller and reader on the 4090 after F523.
Replay all new forecasts and decisions, then independently audit
prefix construction, rankings, arithmetic and thresholds on CPU.
