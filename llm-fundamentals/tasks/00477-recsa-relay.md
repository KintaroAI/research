# F489 · Can a supervised tree send a single address to another reader?

A model can lose ordinary prediction quality while learning to
search. Can its new search skill be used without taking its forecast?
[F461](../00461-recsa-address/README.md) supervises one head to
prefer the location of a prior mention. [F438](../00438-recsa-force/README.md)
injects a known address into an unmodified, frozen F420 reader.
Connect the two. Neither model can use an answer or the actual cue
position for the route. A useful address must be estimated.

## Sending one ID

Use the frozen F461 Address and Offset terminal models on F431's
128 development questions at 4K and 16K, with text inserted before
the story or between the two mentions. Each model receives exactly
the same input as in F461. Save the actual eight groups visited by
final head zero, totaling at most 64 leaf comparisons. Rescore
these leaves with that head's original pre-softmax scores, query
rotation by rank and causal mask. Choose the highest score at a
position strictly before the query. Break ties by earlier position.
If no earlier leaf exists keep the current position. Do not mask
words or select only names. Each edited prompt gets its own
independent search. Comparing to [F441](../00441-recsa-locate/README.md)
will be descriptive because that locator scans possible mentions
and is invariant to the edited word.

Open the group suggested by the chosen position in all heads of
all layers at the answer query in the frozen F420 Learned reader
using exactly F438's intervention. No mixing of the two models'
forecasts. The sender still processes the full input. Count one
additional tree pass, separate frozen weights, the repeated final
leaf scoring and the width of the address in bits. This is an
assessment of reuse at a price, with no speed claim.

## Controls and decisions

Compare **Relay** against **Displaced** using F461 Offset as sender,
**Nearby** with bit five flipped on the proposed position,
and ordinary **Free** from F438. On a proposed group that would
be shifted into the future, use the original proposed position.
Report the fraction affected by that exception. Nearby shares the
64-token region of the proposal. Keep the actual F461 answers and
the F438 forced-correct intervention as diagnostics. Report exact
selected token, correct group and correct group on both edits
separately from solving both answers.

Test 4K and 16K separately. Require at least 25% of the 128
interrupted pairs with a correct group on both edits. Require
25 strict interrupted wins at 4K and 15 at 16K. At both lengths
require at least ten additional strict wins over each control with
a positive lower bound for each difference, and at least 90%
retention against Free on intact questions. Report those joint
decisions and whether the interrupted guards alone pass.
Also report combined intact plus interrupted change per story
against the sender's own predictions, with a positive point and
lower bound required to claim an improvement in that average.
Resample whole stories 5,000 times with replacement, seed 4891.
Point misses are negative. Interval misses alone are inconclusive.
Reused open questions, no training, no selection on the closed exam.

## Admission and replay

Recover both F461 senders' visited groups and F438 Free and Exact
scores at 4K. Check that future changes leave the route unchanged,
that it uses the actual visited groups and that invalid leaves
cannot win. Test the receiver including per-edit forced openings,
causal coverage and unchanged work. Check displaced labels, bit
flips, ties and decision boundaries on fixed fixtures. Stop for
any nonfinite score or changed archived results. Recompute outputs
in a fresh process. Audit winner choice, work, positions, counts,
paired tests and decisions independently on CPU. Preserve traces.
