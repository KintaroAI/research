# F579 · Can the reader recognize a returning passage quickly enough?

**Passage value passed · Deployment failed** · [Plan](../tasks/00567-recsa-permute.md) · [Checks](../tasks/00567-recsa-permute.json)

Move 128 preceding subwords 4,096 steps back in a later open
stream. Measure the first 128 returning IDs from an arbitrary
clock phase without signaling the return.

[Runner](../dev/recsa_permute.py) · [Histories](../dev/recsa_permute_data.py)
· [Scoring](../dev/recsa_permute_score.py) · [Tests](../dev/test_recsa_permute.py)
· [Independent replay](../dev/audit579.py) · Source `e36731dc` · Tag `exp/00579`

**The extra four-bit requirement missed the most useful part of
the return.** It kept 43.6% of Original's source-specific gain
when we measured from the first returning token. On the earlier
[F575](../00575-recsa-defer/README.md) endings it kept 85.1%.
The histories, source positions and scoring spans all changed.
Within this comparison, the first 32 positions account for
about 78% of the loss in passage gain from restricting the calls.

### Run a real stream and transpose two of its pieces

In each of 1,536 consecutive 512-token windows choose a position
unrelated to sentence and story boundaries. Take the preceding
128 subwords A and the 4,096 before that B. The next 128 subwords
C are the target. Read B A C as written, A B C after interruption,
then replace only A with unrelated earlier text in the latter
case. These windows use a later open F257 segment outside
[F567](../00567-recsa-tape/README.md)'s score range. They cover
all 384 offsets from zero through 383 four times each.

| Rule | Saved on interrupted C | After subtracting Removed | Hits on A | Interrupted calls | Intact calls |
|---|---:|---:|---:|---:|---:|
| Original | .02446 | .02413 | 901 | 14,817 | 11,704 |
| Positive | .01373 | .01334 | 725 | 8,286 | 1,248 |
| Two | .01126 | .01092 | 649 | 6,890 | 266 |
| Four | .01084 | .01051 | 604 | 6,230 | 71 |
| Tail | .01102 | .01067 | 595 | 3,016 | 63 |
| Pace | .00919 | .00879 | 472 | 4,561 | 4,117 |

Savings are bits per target ID over GuardCopy, which already
adapts its recent context and remembers exact continuations.
Hits count windows with at least one issued lookup inside C
overlapping the earlier source. Each call column counts all
24,576 opportunities, including those outside C. Four cleared
the passage benefit thresholds on both the raw and the
source-specific comparisons. The latter saved .01051 [.00864,
.01252] against .02413 [.02059, .02804] with Original.
Four missed the 80% requirement by .00879 [.00643, .01124].
On intact C it cost .000056 extra over Anchor.

| Where the reader helped over GuardCopy | First 32 | Second 32 | Third 32 | Last 32 |
|---|---:|---:|---:|---:|
| Original | .04451 | .03311 | .01612 | .00408 |
| Four | .00212 | .02135 | .01564 | .00424 |

By offset quartile, Four saved .01114, .00806, .00919 and
.01496. It lost probability to Anchor in 239 interrupted
windows versus 216 for Original. No rule cleared every deployment
requirement. Test an earlier signal of change.

### Verification

Use the [Makefile](Makefile) with fresh OUT on the 4090.
Run `make test preflight`, inspect, then `make run verify`.
The known-source pilot saved .85862 over displacement.
Original-price controls, transposition, suffix perturbation and
eligibility passed. A fresh replay reproduced the forecasts.
Independent CPU checks covered the visible and queried texts,
sampled tree traversals, prices, sorted prior matches, mixture
odds, call counts, intervals and decisions. Both development
suites passed. The 5,000 paired circular draws used blocks
of 64 windows to reflect overlap in prior context. This
remains a synthetic test on reused open text. Timing is
a replay of calls, with no latency measurement.
