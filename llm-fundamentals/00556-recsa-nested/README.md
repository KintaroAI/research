# F556 · Can a protective mixture preserve a local alternative?

**Primary passed · Secondary intact limit missed** · [Plan](../tasks/00544-recsa-nested.md) · [Checks](../tasks/00544-recsa-nested.json)

Use archived, causal 32-ID forecasts from F554. Separate the
benefit of shortening a local context from the value of retrieval.

## Results

A memory consulted every 32 subwords adds predictive value even
when the local reader can shorten its context. The strongest local
comparison already captures about half the gain. Reducing how often
a bad read gets another chance also costs real gains.

The [F554](../00554-recsa-reconnect/README.md) prices correspond to
2,048 stories of 128 scored subwords in three placements. Each row
below compares sequential probability mixtures. The price of the
next token updates the odds only **after** predicting it.
Local mixes 512 and 96 recent subwords. Nested mixes Local with a
second reader that chooses between 96 recent subwords and the
retrieved passage plus 32 recent subwords. This inner choice resets
on each new passage. The outer choice starts with a 25% prior for
the second reader and carries through all 128 predictions.

| What changed relative to Nested | Nested saving in bits per subword | Paired 95% interval |
|---|---:|---:|
| Interrupted, Local only | .08576 | .08098 to .09037 |
| Interrupted, replace memory with 32 local | .03893 | .03504 to .04274 |
| Interrupted, replace memory with adjacent 128 | .07528 | .07041 to .07994 |
| Interrupted, displace retrieved passage | .07978 | .07523 to .08424 |
| Interrupted, carry inner odds through new lookups | .04933 | .04653 to .05214 |
| Removed, Local only | .01463 | .01293 to .01648 |
| Intact, Local only | −.00318 | −.00321 to −.00315 |
| Intact, standard 512 local | −.00595 | −.00610 to −.00577 |

The primary interruption-specific gain was .07113 [.06694, .07524].
The secondary intact comparison against 512 alone failed the .005
limit. Giving the second reader a 12.5% prior instead cost about
.00424 intact versus 512, retaining .08118 on interrupted stories
versus Local. This is a development diagnostic. Confirm a protected
prior against the strongest shorter-context control on fresh data.

## Limits and checks

Nested can lose at most .41504 bits **per 128-token sequence**
relative to Local. It still lost on 2,040 intact and 583 interrupted
stories, and a single interrupted prediction cost 13.05 extra bits.
The bound assumes the evaluation reset. The three views require
3,444 dense input positions, 384 vocabulary projections and four
lookups per story without caching. No new GPU timing. Interruptions
are artificial, and subsequent text uses true previous tokens.

Use [Makefile](Makefile) with fresh OUT, run `make test preflight`,
inspect, then `make run verify`. Tests checked timing of updates and
reproduced both F554 policies. Fresh replay and separate CPU audit
verified costs, odds, bounds, thresholds and 5,000 paired bootstrap
draws over whole story triplets. Both development suites passed.
