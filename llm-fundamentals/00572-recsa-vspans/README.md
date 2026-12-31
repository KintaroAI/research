# F572 · Does a retrieved passage help beyond literal phrase matching?

**Both paths added value** · [Plan](../tasks/00560-recsa-vspans.md) · [Checks](../tasks/00560-recsa-vspans.json)

Give adaptive Local and the passage reader identical access to
earlier literal matches. Measure the value of keeping the reader.

[Runner](../dev/recsa_vspans.py) · [Priors and scoring](../dev/recsa_vspans_score.py)
· [Rolling lookup](../dev/recsa_echo.cpp) · [Tests](../dev/test_recsa_vspans.py)
· [Audit](../dev/audit572.py) · Source `7f2cd6e9` · Tag `exp/00572`

**Adding the reader to a full phrase cache saved .04646
[.04359, .04934] bits per subword on interrupted endings.**
Adding the phrase cache to the reader saved .01305
[.01045, .01602]. Both helped. About 79% of the original
reader gain came on positions where this literal memory
could not vote for the observed token.

Each entry is the cost per ID on the same 128-token endings.
There are 2,048 triplets. Access to the pre-interruption text
distinguishes Interrupted from Removed. The clock has no access
to the story boundaries. Each arm gets the true previous IDs.

| Cost, lower is better | Interrupted | Removed | Intact |
|---|---:|---:|---:|
| [Adaptive Local](../00564-recsa-phase/README.md) | 2.73993 | 2.73993 | 2.47762 |
| Local with [512-ID votes](../00569-recsa-echo/README.md) | 2.73140 | 2.73140 | **2.46145** |
| Copy, Local with full votes | 2.72532 | 2.73390 | 2.46562 |
| History, passage reader | 2.69191 | 2.73893 | 2.47845 |
| Both, History with full votes | 2.67886 | 2.73293 | 2.46646 |
| Copy with stronger prior | 2.71981 | 2.73148 | 2.46192 |
| Both with stronger prior | **2.67405** | **2.73050** | 2.46276 |

Removing the source reduced the improvement from opening
passages on top of Copy to .00096. The paired difference was
.04550 [.04267, .04839]. On Intact, passages cost .00083 on
top of Copy. Relative to 512-ID voting, a full copy horizon
helped on Interrupted by .00608 and hurt on Removed and Intact.

| Literal vote at the target, Interrupted | Positions | Contribution to original History savings per ID |
|---|---:|---:|
| No earlier matching pair | 94,437 | .01557 |
| No correct vote among the longest eligible matches | 103,628 | .02254 |
| At least one correct vote | 64,079 | .00991 |

The votes are over the longest ties among up to 16 earlier
occurrences of the last pair. We extend each suffix up to 16
subwords. Other patterns and earlier copies could still help.
Classifying the last two rows uses the target and is only an
evaluation. This does not establish semantic understanding.

### Reproduction and limits

Each history starts with a .95 prior on no copying, or .50
in the stronger variant. Odds adapt separately on the actual
previous 512-step stream. Both versions of the reader and the
local forecasts are frozen. The full horizon covers all available
earlier IDs up to 16,384 and uses an out-of-vocabulary sentinel
before the first ID. The placement, timing and forecasts are from
F564. The 5,000 paired bootstrap draws sample the reused triplets.
This measures prediction quality on artificial interruptions.
It gives no speedup or uninterrupted-text claim.

Use the [Makefile](Makefile) with a fresh OUT and
`make test preflight`, inspect, then `make run verify`. The
initial preflight looked up the ancestor panel digest. Binding
the actual F558 panel through its source manifest fixed this.
A fresh process reproduced all results. A separate sort of
earlier occurrences, joint probabilities, labels, intervals
and decisions passed for all histories, as did both suites.
