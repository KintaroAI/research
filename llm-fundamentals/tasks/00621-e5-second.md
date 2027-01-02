# F633 · Spend exactly half the second searches on more uncertain returns

Does the similarity of the first four passages identify which
requests should receive a second search? [F573](../00573-recsa-selectread/README.md)
found a gap-based decision weak in a language-model reading experiment.
[F576](../00576-recsa-secondvalue/README.md) improved on random
assignment with a fitted policy, yet missed its target. Test two simple
causal signals directly on the [F632](../00632-e5-dual/README.md)
memory task. No model fit. One CPU analysis with a 45 minute limit.

## Policy and cost

Replay only logged searches with scores and original IDs validated in
F632. At 131,072 entries use a narrow Time query first. Never give
the policy a question ID, group, label, position, order name, correct
rank, later query, or score from the second path. The policy always
gets the four first-path scores. If it spends a second call, open
the narrow Near search and fuse with the existing four. Keep their
ordering under F632 ties. Give the same owner of the first-path memory
exactly one extra call per consecutive pair of requests. If it passes
on the first, require the second. If it spends on the first, forbid
the second. Decisions are final before the next request arrives.

**Low score**, the primary test, spends on the first when its top
cosine falls below the median of up to 64 prior top scores. No history
means spend on the first. Update history every request including
forced choices. **Small gap** applies the same rule to the difference
of the highest two scores. Prespecify high score and large gap as
inverted diagnostic signals, alternating first, seeded independent
random order within a pair, and exact expected coin performance.
Include always and never, and a label-aware pair oracle only as an
upper bound. Reset histories on each independent stream. Repeat with
Near first as a secondary comparison. Both directions pay for both
indexes. Any narrower arm is a counterfactual comparison.

Order all 934 endpoint requests without grouping. Use default_rng(633)
to generate 64 complete permutations and a separate stream
default_rng(634) to precompute one fair choice per pair in each
permutation. Use common schedules for the four placements and both
directions. Pay for 934 narrow calls and exactly 467 additional calls
per schedule. Separately replay all seven earlier F632 prefixes, each
with 766 requests, 383 second calls and seeds 633 and 634 reset.
Report policy-dependent work as a counterfactual computed from
measured charges. This is an offline simulation with both paths
already available. No speed or live servicing claim.

## Decision

Primary population is the same 580 full-scan wins on old questions in
original placement. Time kept 267. The two original paths together
kept 381. A fair coin therefore expects 324. Require a positive lower
paired 95% bound against that expectation and recovery of at least
60% of the 114 additional successes. Report low score versus the
seeded coin and alternating control, versus gap and inversions,
and on the three other placements. Require the same sign relative
to expectation in every other placement to describe the improvement
as robust. No selection from schedules. Report mean, min and max across
permutations and paired article intervals from 20,000 draws, seed 624,
on the per-request mean across orderings. The intervals describe this
sample conditional on paired schedules. They cannot capture uncertainty
over new archives.

Report successful evidence retrieval independently of the exact
reference. Evaluate all old requests, later targets, and two-, three-
and four-source cases including partial support. Quantify requests
that improve, stay unchanged or worsen when the second call is spent.
Within the exact subset show additional hits available to a label-aware
oracle choosing one request per pair. A real policy cannot see the
second request before deciding on the first.

## Setup and stop

Pin F632 results, confirmed audits, sizes, support sets and scores.
Reproduce always, never, fused and coin references. Independently
verify queue occupancy, no free duplicate calls, correct tie behavior,
equivalent cost for each policy and every request's first record.
Check known positive/negative synthetic schedules, changes to later
scores, hidden second scores and shifted labels. Stop if future entries
affect decisions, if a requested route was not actually searched in
F632, or if eligibility, charged work or scorer checks fail. No closed exam.
