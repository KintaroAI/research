# F533 · Does a trained recursive summary help the reader?

[F529](../00529-recsa-branch/README.md) improved the search beam
on the original interrupted stories. Transfer its terminal Residual
model without training to [F528](../00528-recsa-openings/README.md)'s
separate 192 matched pairs of Early and Later name introductions.
Use both edits of each story and one real read per selected location.
This development panel has already informed the thresholds. No
closed data or fitting.

## Keep every leaf and query fixed

Use the verified F528 inputs, masks, positions, F520 Hard vectors,
F526 stored scalar and F444 median partition. Search each story
using a beam of eight. Keep the last-level vectors and the original
cosine unchanged. Select the strongest member of the final eight.
Change only the internal representation.

* **Mean** is F528's original normalized sum.
* **Residual** is F529's learned 128-vector merger after 4,096
  updates. Carry its unnormalized outputs recursively. No query,
  source position label, target or stratum enters the merger.
* **Damaged** exchanges learned sibling messages as in F529.
  Count its shortlisted and winning groups as a search control.

Raw keeps descending cosine. Separately use Key, the [F526](../00526-recsa-keyprior/README.md)
stored scalar added to cosine divided by .07 **after** selecting
the eight finalists. Preserve original order on ties. Count actual
node scores including single-child carries and list corrections,
parent vectors, construction effort and added model storage.

At the supplied question time open one aligned group of eight in
F528's frozen Age4 reader, keeping its original positions in the
record and placing the keys at apparent ages 128 through 121.
Use unchanged Age4 when already in the exact band. Use F528's
verified Mean and exhaustive Scan results as anchors, with and
without the scalar. Compare Residual Raw and Key through actual
reader inference on all 384 stories. Deduplicate identical requests
within a story. Keep missed first choices and unsuccessful reads.
The reader receives neither stratum nor correct address.

## Decisions

Use three distinct tests against Mean. Primary retrieval uses Raw.
Require at least 15 more stories reaching the aligned cue group
in the final eight, and test separately for at least ten more
first proposals hitting the group. For actual reader gains require
at least eight more strict wins. This is most of the ten-win
difference between the original Group and Scan. Each test requires
a positive lower 95% paired bound, no net decline on Later and at
most 2% extra tree comparisons. Assess Key first hits and strict
wins using the same tests separately. Point misses are negative,
uncertainty alone inconclusive. Resample 192 matched Early and
Later sets, both edits intact, 5,000 percentile draws, seed 5331.
Report differences between strata, exact positions, hits gained and
lost, oracle overlap, wins on missed groups, full-vocabulary first
choices, both-first, same Scan wins and remaining gaps to Scan.
Do not claim streaming speed or natural safety.

## Checks

Bind verified F528 and F529 data, F520 locator, learned parent and
F435 reader. Require exact causal views for both edits and under
hidden-suffix damage. Replay the F529 Mean and Residual rankings,
including 199 and 240 shortlisted groups. Verify all 384 F528
Mean ranks and costs, original 210 shortlist and 123 first hits,
95 strict wins and exact matches on the first eight Mean story
predictions under Raw and Key. Recheck F528's separate positive
and wrong-address pilot. Test unchanged leaves, comparison counts,
ties, decision boundaries and a damaged control. Stop for a failed
control, nonfinite output or broken pairing. Require a fresh replay
of new forecasts, independent CPU tree and outcome reconstruction
and no changed weights. No new training.
