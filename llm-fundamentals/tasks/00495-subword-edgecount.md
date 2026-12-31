# F507 · Give the shared merge the size of each child

[F501](../00501-subword-edgepractice/README.md) retained
the original two- and four-leaf tasks. Giving the same
parent one eighth three-leaf practice still failed on both
groupings. Can the number of passages beneath each child
help the merge distinguish leaves from merged children?

## Single change

Each child covers one or two original 48-ID passages.
Subtract one from both child counts. Add a learned
bias-free projection of these two scalars to the first
512-dimensional hidden preactivation, before GELU and
normalization. Initialize both columns to zero. Keep all
other weights identical to the starting weights of F501.
All calls use this same projection. It adds 1,024 trainable
weights to the original 322,076. The shape determines the
counts without looking at the input text, donor or answer.
The extra projection is paid. Fixed topology needs no
per-example storage for counts.

Every intermediate merge has two leaf children. At the root
use counts (1,1) for a short row and (2,2) for a deep row.
For Right, M(B,M(C,D)), pass (1,2). For Left, M(M(B,C),D),
pass (2,1). Here B,C,D are the last three chronological
leaves. A precedes them for the four-leaf task. Never train
on the opposite triple or its counts in a given fit.
Leave both counts unchanged for matched controls and donor
interventions. Keep every Q4 intermediate and the 28-byte,
16-position final delivery unchanged.

## Exact matching

Use the [F501 protocol](00489-subword-edgepractice.md)
with its complete schedule, gates and open data. Six fits
total, Right and Left practice each with intact, Latest and
Broken versions. The same 4,096 batches of 256 yield 32
short, 32 three-leaf and 192 deep examples in every update.
Keep the F501 initialization, frozen components, ordered
features, optimizer, rates, three parent calls per row,
one objective and 8,388,608 scored subwords per fit.
For Latest duplicate C,D for A,B on deep rows and C for
B on triples. For Broken, displace A,B or B by half a batch
during training only. Use the mirrored F501 assignment.

Check terminal weights only. At both 1,024 and 4,096
updates, on the separate 512 pilots require .02 savings
over whole-root displacement at all three practiced
sizes for every fit. Stop for a failed prerequisite,
failed pilot, nonfinite values or campaign end. Complete
training before scoring terminal weights on the panels.
No report-panel tuning. Keep the closed exam sealed.

## Decisions

1. Primary is Right after Right practice. Save at least
   .005 bits per subword overall and .10 on B-only targets
   against each of dedicated F487 Short, the same weights
   on C,D and substituting a donor for B. Require positive
   paired lower bounds and all margins on each of the four
   F497 panels.
2. Test the unpracticed Left independently. Repeat the two
   tests after Left practice with the directions reversed.
   Keep familiar and unseen results separate. Secondary
   results cannot rescue the primary. Keep F501's stronger
   matched-control requirement of the same margins against
   both Latest and Broken on the corresponding grouping.
3. Keep F501's two- and four-leaf retention and control
   gates on its three original panels. Distinguish retaining
   those tasks from passing all practiced tasks. Keep
   F501's comparison to Quarter and report C-only, D-only
   and New differences.
4. Separately measure the effect of adding counts for each
   training and test grouping against the corresponding
   F501 intact checkpoint. To claim an improvement require
   a positive lower bound on every panel, independently
   overall and on B-only targets. To test whether the
   learned model uses correctly oriented counts at inference,
   score each intact triple with just the root counts reversed
   and also both set to one. Require positive lower bounds
   over both interventions on every panel for each such
   claim, separately overall and on B-only targets. These
   controls use the same weights and inputs. They cannot
   change the primary outcome. A cost change after count
   substitution alone does not prove improvement over F501.

Use original F501 masks and 5,000 whole-donor-pair bootstrap
draws with seed 4872. Report negative for a point miss,
inconclusive for interval-only misses. Retention uses the
same strict upper penalty bounds. The single training
seed, familiar report panels, extra parameters and simple
fixed shapes limit generalization.

## Before fitting and verification

Repeat F501 admission checks for original references,
raw signals, counts, training features, assignment, causal
inputs and all six disposable updates. Confirm F501
archived control costs and outcomes from saved per-target
predictions. Require exact F501 initial messages on each
practiced route with zero projection. Check active count
gradients, independent column effects and zero gradients
on unused passages. Verify all merged messages at their
serialized precision. Recompute terminal forecasts in a
fresh process. Audit schedules, counts, interventions,
forecasts, scores, bounds and decisions independently on CPU.
