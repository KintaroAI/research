# F407 · Isolate the fallback when retrieving a distant name

[F400](../00400-subword-backtrack/README.md) found 46 older names
with a 288-subword walk, keeping only six of 116 Recent wins.
[F404](../00404-subword-protected/README.md) kept all 116 but
recovered just eight of those 46. Both the route and the text
changed. Can the original long prediction keep its older wins
if we give only the fallback more recent context?

## Five things held constant

Replay both open archives on CPU. Use the same 384 stories,
name edits, route for each spelling, acceptance decisions and
frozen reader predictions in every within-archive comparison.
No new inference, training, policy tuning or closed inputs. Use
two competing probabilities for the next name only. There is
no later token to inform any prediction.

| Long prediction | Query | Walk input | Short prediction |
|---|---|---|---|
| F400 | Last 96 | Two predecessors, anchor, last 96 | Last 96 or last 160 |
| F404 | First 96 of the last 160 | One predecessor, anchor, last 160 | Last 96 or last 160 |

Each row changes one thing, the number of recent subwords in
the short view. Comparing rows changes the bank, ordering of
retrieved and protected text, query and routing **together**.
Keep the two indexes (Tree and Rare), candidate pricing and
gates from the corresponding archive. For each row compare
Walk to its own winner alone (Anchor) and the length-matched
filler predecessor control (Unrelated). No new search.

Use all three policies from the two studies. Force always takes
the long view. Hard uses it on acceptance and the short view
otherwise. Soft uses 75% long probability on acceptance or
6.25% on refusal and the remaining weight on the short view.
For fixed routes use the original coin spelling to choose the
same route for both reads. For live routes take each spelling's
own selection from the two original index builds. Live results
can include other stories' changes. Pair membership, candidate
answers and true cue location enter only scoring.

## Checks and decision

Verify both archives, frozen models, edited inputs and coin
alignment. Reproduce all original fixed and live counts for
both indexes, policies and shared controls. Require the exact
F400 six shared wins, 46 older wins and one additional near win
against Recent. Check that neither short view differs across
older edits. Count no near win as distant retrieval. Exercise
live spelling assignment, strict ties, mixture weights, acceptance,
costs and decision thresholds on synthetic examples. Stop on
setup or replay mismatch or a stage exceeding 15 minutes.

**Primary** is F400 long plus the latest 160 in the short view,
fixed Tree Soft Walk. Keep [F404's criteria](00392-subword-protected.md).
A win requires a strict preference for each edited version's own
next name over the other on both versions. Retain at least 111
of the 116 Recent wins and recover at least 23 of F400's 46 older
wins. Require at least five percentage points net over Recent
with a positive paired 95% lower bound. A point miss is negative,
an interval miss alone inconclusive. Apply the same checks to Rare.

Report all four combinations on each index. Show near, middle
and far wins, retention and recovery, acceptance, logical reader
positions, gains and losses. Compare both short views at fixed
long predictions, Tree versus Rare, F400 versus F404 at equal
short length and Walk versus its own controls on the 256 older
cues. For Soft use 5,000 paired story resamples within bands
with NumPy seed 4042 to match the earlier intervals. Other than
the primary test these are diagnostic. Reproduce every score
and recount independently in probability space. The stories
and starting outcomes are known. Only the two crossed settings
are new.
