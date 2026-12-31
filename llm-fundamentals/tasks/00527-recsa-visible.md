# F539 · Use visible word likelihood to choose one memory

[F533](../00533-recsa-branchread/README.md)'s recursive summaries
put the correct group among eight choices 235 times but opened it
only 127 times. Try using the already observed question itself as
evidence for each choice. A useful passage should help predict
these words from one another. Test whether this helps the real
reader and whether any gain requires the right question.

## Keep the search and tokens fixed

Use all 384 F533 stories, preserving 192 matched Early and Later
sets with two edits each. This is a reused open test panel. The
evaluator supplies the prediction time. Reuse F533's verified
Residual finalists, [F520](../00520-recsa-mining/README.md) Hard
cosines, [F526](../00526-recsa-keyprior/README.md) stored values
and [F528](../00528-recsa-openings/README.md) masked source views
and questions. Freeze all weights. No threshold sweep, fit,
extra search or closed exam.

For each candidate join the 24 visible wordpieces to each side
of its center, with one masked center between them, to the last
32 observed wordpieces. Map every F441 detected name and the
center to the mean of the 10,000 text input embeddings. Pass
these 81 vectors through the frozen F258 terminal causal model
in FP32. Count the natural log probability of each unmasked
question token given only the vectors before it. Keep the first
four question tokens as context but omit their losses to reduce
the jump at the join. Add the remaining log probabilities. The
eight candidates for a question have exactly the same scoring
positions. Center the eight sums on their mean for convenience.

## Choices

* **Raw** uses F533 cosine divided by .07.
* **Evidence** adds one quarter of the centered sum in nats to
  Raw. **Exchanged** changes just this extra signal by rotating
  questions 192 stories within the same stratum. Keep each
  story's own original shortlist, cosine and reader question.
* **Key** adds only the F526 stored scalar to Raw. **Combined**
  and **Combined exchange** repeat Evidence and Exchanged with
  Key as the base. Also check choosing with the stored scalar
  alone. Show diagnostic rankings by added score alone.
* Break ties in original order. Read only the winning aligned
  group of eight. Use F533 Age4 at apparent ages 128 through
  121 with unchanged fallback inside the exact band. Cache
  identical choices per story and retain the original Raw and
  Key reader results. No edit, name identity, target, stratum,
  question label or source location label enters the extra
  scorer.

## Decisions

Primary success requires at least eight more strict reader wins
than both Raw and Exchanged, positive lower 95% bounds and no
net loss on Later in either comparison. A strict win requires
both edits to favor their own name over the other. Use the same
separate tests for Combined against Key and Combined exchange.
Test first hits of the aligned source group separately with
a minimum gain of ten. A point miss is negative and a bound-only
miss inconclusive. Use 5,000 paired draws of 192 complete matched
sets with replacement, seed 5282. Keep all misses. Report exact
name positions, first choices against the full vocabulary, both
edits first, wins gained and lost, and the remaining gap to
supplied-address wins among the eight. Compare directly to the
strongest archived baseline, including full Scan with Key.
Count the fixed search, scoring passes, predictions, vocabulary
projections, extra model storage and actual reader requests.
This is a test of signal value. No speed claim.

## Qualification and audit

Check F258 weights and reconstruct F533 rankings, the 235 covered
cases, 127 Raw and 138 Key first hits and 98 and 104 strict wins.
Require exact masked views across edits and hidden suffix damage.
Replay F528's 32 supplied-address controls and at least eight
real Raw and Key reader forecasts. Check alignment of visible
loss against direct causal prefixes, masked target exclusion,
score arithmetic, exchange, ties and decision gates. Test the
terminal scorer on the first 512 F441 training pairs in consecutive
sets of eight. Each true key should explain its own question.
Require at least 20% top-one retrieval by visible likelihood
alone and an advantage over rotating the questions by one in
each set. This is only a calibration check on a familiar source.
Stop on any failure or nonfinite scores. Require fresh exact
forecast replay and independent CPU reconstruction of visible
score aggregation, rankings, reader outcomes and decisions.
