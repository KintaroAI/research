# F572 · Can a literal copy policy explain the F564 gain?

[F569](../00569-recsa-echo/README.md) benefited from repeating
phrases on original text. In [F564](../00564-recsa-phase/README.md)
a passage reader helped when stories resumed without a signal.
Check whether ordinary suffix matching can get this gain more
simply, and whether adding the two mechanisms helps.

Use every one of F564's 2,048 triplets. Reproduce the original
clock, 512 forecasts and identical final 128-subword endpoints.
Check the targets against the actual histories. No model updates,
no other data or closed exam. The local model adapts between 32,
96 and 512 IDs. History adds an older 128-ID passage if the 512
history has less than a four-bit advantage over the 96 history
on preceding observed text, as in F564.

On both sets of prices run F569's exact suffix votes. Keep all
observable history (16,384 successors, padded with an out-of-vocabulary
sentinel only to initialize the index), up to 16 earlier matches
of the two-ID suffix, extend to 16 IDs, and count a uniform vote
among longest ties. The sentinel can never match the observed
last pair. Also run a 512-ID copy horizon with Local. Start each
512-forecast stream with F569's .95 prior mass on copying nothing.
Each base has its own posterior, independent for every history.
No adaptation across the repeated versions of the same text.
As a secondary stronger copy prior, redistribute the .95/.05
prior to .5/.5 over the same zero and five nonzero choices.

Primary success requires at least .02 bits per ending ID adding
History to Local with full votes, and .02 more benefit with the
source in the bank than removed. For safety require at most .005
added bits per ID over Local with full votes on intact and removed
endings. Require positive lower endpoints for each benefit and
the lower safety endpoints within tolerance, using 5,000 paired
bootstrap draws over story triplets. Point failures are negative,
additional interval failures inconclusive. Report the sensitivity
to the stronger prior. Separately ask if adding full votes helps
History on interrupted endings by .001 with positive lower endpoint.
Also compare the full voter to near and the reader without votes.

As a diagnostic, separate positions with no valid match, matches
without any correct successor, and correct support. Report their
counts and contributions to the **original** Local minus History
gain. Only the first category is knowable before the target.
Votes that fail to include the observed ID cannot directly copy
it. Such positions can still benefit from copying elsewhere in
a phrase or from shorter associations.

Before scoring require matching archives and time offsets, planted
successes and failures, hidden suffix, strong prior, independent
streams, cumulative probability bounds, bootstrap and decision
controls. Repeat from scratch and use independent CPU verification
of addresses, winning votes, mixtures, intervals and decisions.
