# F666 · Can a cue tell when a transfer is missing?

[F665](../00665-e5-confirm/README.md) asks the known participant's
role question on four ranked candidates. Every archive has an answer.
Test how often this check accepts the wrong record when the right
one disappears. Replay the open, pinned F656, F662 and F665 evidence
once on CPU. Allow ten minutes including qualification and review.
No new calls to a model, training, tuning or closed exam.

## Matched pairs

Keep the same 8,192 cue and archive combinations. Score the exact
64 E5 dots in float64, descending with lower local ID first. Remove
the lowest-ranked record sharing neither person with the source for
the positive case, or remove the source for the negative case. Both
retain 63 records. Recompute the first four by filtering the complete
order and verify identical positive shortlists to F662. The negative
may promote the original fifth candidate.

The constructor may see the designated address. The selector receives
no addresses, removal flag, scores, targets or prompt index. Process each
request independently. Output only a position within four or abstain.
Write all decisions before attaching targets and final reader responses.

## Policies and controls

* StrictRole uses only the known name and four cached Aligned predictions
  for the known role. Take the first exact match, abstaining if none.
* Confirm falls back to E5 first. WrongRole uses the opposite role
  for the match and abstains if none. Include E5 first and always abstain.
* Rule4 takes the first strict F662 Aligned grammar key matching name,
  role and color within four. Text uses the true text key within four
  as an oracle. Both abstain if none. All selectors use E5 order.
* Once chosen, read the requested role from the F656 Aligned response
  at the selected record. A tied answer never matches. Keep all 8,192
  pairs, including targets missing from the original top four.

## Decision

Pin every source. Require all four positive candidates in exact order
and the original F665 choices for Confirm, StrictRole and Rule4 on
all requests. Verify paired removal, tie, abstention, role reversal
and fallback on fixtures. Independently replay the rankings and counts.

StrictRole passes only with at least **7,373 of 8,192** correct
addresses with correct answers on positives and the same minimum
rejections on negatives (at least 90% each). Report each arm on
both margins, answer-only, address-only and paired joint success.
Also count pair and color panels satisfying both tests on all 16
requests. Classify false accepts by whether the selected true record
shares the known actor but has the wrong color, role, both, or lacks
that actor. This is a finite deletion test with one narrowly matched
control per request. It tests neither arbitrary archive growth nor
rejection of open-ended questions.
