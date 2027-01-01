# F606 · Translate a question into two choices

## Decision

Can a frozen reader identify the owner being asked about and the property
of that person? Keep memory access bounded and use an explicit agreement
check to avoid F605's unstable interpretation of two handovers. The
model sees the question alone before any lookups. The program provides
the activity and item, a small inventory of times and properties, and
an interpreter. A wrong program can still generate a plausible response.
Count it as a failure.

## Fixed task

Use F603's exact journal and questions' cutoffs. Ask six things per
object. Request the person who owned the item initially, between the
two transfers or after both. Independently ask for the name or present
city of that owner. Test the two last city compositions absent from
F604, using the actual earlier visits of those people. Check for
agreement before a middle answer. A missing or conflicting required
report is a request for more evidence. Charge the lookup before hiding
a second report for a missing case. For a conflict use the later F604
cutoff. Reuse the identical program on damaged inputs. Score missing
and conflict separately for both properties. A correct decline requires
that the actual affected link was queried. No new observation labels
or model fitting. Verify the explicit reference program on clean
literal recordings as well as the actual predicted roles. Keep the
two original field values even when erroneous. Do not supply the owner.

Use Qwen2.5-3B-Instruct at F590's revision on GPU 0. Select time and
property in two independent one-token decisions. Read the best of the
declared single-token choices, no tie breaking. Record raw output too.
Compare definitions alone with definitions plus four example questions
covering the three person requests and the first owner's city. Give
no example of the two held-out combinations. Use both normal and
reversed choice presentation with the same meanings. Keep wording
and prompts fixed before inspecting the independent main phrasings.
Compare a small literal cue rule written before reading those phrasings
and an oracle time and property. Run two separate pilot phrasings per
combination on F603 pilot names. Main uses eight independently authored
phrasings per combination, all original main names and items and both
verb sets. Reuse identical query strings within each condition. Template
sets are open tests. An unseen combination here means absent from the
four in-context examples, never a claim about model pretraining.

## Admission and measure

Check the exact item, fixed cutoffs, role, property, single-token
choices and prompt round trip. Require perfect literal answers and
witnesses across all six combinations and adverse alternatives on
the pilot. Demonstrate that changed time and changed property
independently corrupt the proof or result. Fail on duplicate/missing
templates, assignments, leaked keys, bad cutoffs or accepted ties.
Stop on a broken interface. The selected program itself is under test.

Evaluate every main wording on all 512 item histories. Give primacy
to joint time and property correct under both choice orders on distinct
wording/item inputs, then to the fraction of decisions with the right
program, evidence and response. Report per combination, name versus
city, unseen city combinations, order changes, refusal reasons and
first wrong step. Require at least 80% robust program accuracy in each
combination and 95% strict rejections in each adverse group. Count
distinct wording templates perfect over all items separately. Compare
example gain over definitions with 5,000 paired resamples of entire
wording templates within each of six combinations at seed 6060.
Require a positive lower 95% interval before claiming a gain. Include
calls, input positions with and without reuse, visits and the program
cost of an extra read. The evaluator can inspect labels, the model and
the interpreter cannot. One disjoint pilot and one main comparison
with replay and CPU audit. Cap at 55 minutes.
