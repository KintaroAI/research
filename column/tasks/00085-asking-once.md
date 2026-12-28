# 00085 · Which ninth report is worth asking for?

**28 December 2026** · [C94](../00094-asking-once/README.md) · [C91](../00091-crossed-pairs/README.md)

C91 had a perfectly trained third route in 583,240 ties where
it kept an older choice. [C78](../00078-first-disagreement/README.md)
found a clean disagreement useful when both answers already
existed. [C49](../00049-practice-selection/README.md) selected
questions by disagreement. [C54](../00054-cell-curiosity/README.md)
showed how unanimous mistakes can hide an important question.

**Hypothesis.** One more report will help if we ask where the
explanations that fit practice disagree. Allowing every tied
completion of a readout might expose uncertainty hidden by a
single guess per route. Some tasks exceed the available routes.
Score those even when every candidate fits practice.

## Same starts and a disjoint test

Pin C86's tables and C91's connections and results. Repeat
all 48 old readers and the same 24 new nonlinear rules per
reader. The four raw positions stay fixed. Each task combines
two pair parities through a Boolean rule with one rare entry.
Demand and Shuffled provide the original two message pairs.
If the two groupings differ, include C91's composed pair
from the start, using its supplied wiring. Preserve every
old table and check old outputs before and after.

Use all 12,870 unordered sets of eight distinct raw patterns,
shown in increasing binary order. From the remaining eight
offer each of the 70 four-row pools once. Test on the other
four, **never** on a candidate row from that pool. Keep this
test identical under every policy. There are 900,900 splits
per task. Each split shares practice with many others. These
are exhaustive finite comparisons, not independent samples.

Only original senders see raw values. No learner sees the
generating pairing, rule family, rare frequency, unrequested
labels or test rows. Every practiced answer follows a binary
guess and one correctness bit. Recover the label and update
every available route. Repeat C91's eight-report forecasts
and require its live and frozen counts to match. Only after
ranking the unlabeled candidates may the learner ask about
one and update from its own guess and correctness. Discard
the other candidates. No replay.

## Questions and forecasts

For each two-message route consider all 16 possible four-entry
binary readouts. Keep every route-table combination making the
fewest practice mistakes, including every tie. These are all
consistent combinations when any exist. If none fit, use all
minimum-error combinations. Count each once, including duplicate
functions on different routes. No prior favoring nonlinear
tables or a particular class frequency.

- **Split** ranks the four offered rows by the smaller number
  of retained combinations forecasting zero and one. More
  votes in the minority mean greater disagreement.
- **Leaders** uses the same score with just one current C91
  forecast from each route having the fewest conflicts.
- **Uniform** takes a uniformly random candidate. **First**
  takes the first offered row in increasing binary order.
  **None** spends no ninth report.
- Average ties in Split and Leaders uniformly. This is the
  exact mean over all 24 presentation orders with earliest
  ties. Uniform also matches a control that computes Split's
  scores and randomly assigns them to candidate positions.
  Separately compare **SplitFirst** with First and **SplitLast**
  with **Last** under fixed forward and reverse orders.

Compare the same chosen questions with two forecast rules.
**Priority** uses C91's fewest-conflict route, preferring
Demand then Shuffled then the composition. Use its majority
at each entry and the overall observed majority for tied or
missing votes. **Vote** takes the majority of all retained
route-table combinations for the row. Resolve ties by the
observed overall majority and finally zero for both rules.
Also reverse Priority's route preference at evaluation to
check sensitivity to the supplied ordering.

## Decisions and checks

The main outcome is error on the four held rows averaged
equally over tasks and splits. Compare the ninth report at
equal data access. Charge the extra screening separately.
Integrate over question ties exactly, with 12 integer weight
units per pool. All hypothetical ninth choices must be
separate continuations of the same start. Precompute local
forecasts only when pooling independent identical work.

1. Credit Split for useful selection under Priority if it
   has strictly fewer held errors than Uniform, First and
   None overall, losing to Uniform on no layout. Require the
   same separately for Vote. A gain over None alone establishes
   the value of a report, leaving question selection unresolved.
2. Credit an advantage from considering tied completions only
   for fewer held errors than Leaders overall and on tasks
   that the available messages can represent. For robustness
   require gains over the corresponding fixed baselines with
   both directions of pool order. Report ties as inconclusive
   and show the reversed readout preference separately.
3. Credit Vote as a better predictor if it beats Priority before
   asking and after the same Split query. Separate gains from
   using a different predictor and a different question.
   Report gains or damage on unavailable tasks independently.

Break out tasks with representable and missing rules, all
three target groupings on different routes, and the zero-
conflict C91 ties on tasks needing the composition. Classify
these only for evaluation. Report cases with no consistent
explanation, ties, predictions before feedback, exact functions,
changes in held errors, examples of harmful choices where
available, calls, vote counts, storage and actual CPU costs.
Retain enough evidence to reconstruct each decision and score.

CPU only, open probes. Stop for changed starts, leakage,
mismatched C91 counts, budget errors, failed independent
reconstruction or nonidentical summary, evidence or viewer
on repeat. No tuning.
