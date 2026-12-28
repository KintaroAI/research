# c/00071 · Can one saved pair recognize a returning rule?

**Complete · 2026-12-28** · Source `c/00071` (`c530a9ef`) · [Plan](../tasks/00062-pair-recall.md) · [Model](../dev/pair_recall.py) · [Reproduce](Makefile)

**Yes, for receivers that had learned both rules.** After a silent
return, restoring one saved pair cut mistakes on the first 32 scenes
from 1,251 to **590** per 2,560 answers. Restoring its inputs with
empty votes gave 801. Those extra 211 mistakes all came before
scene 32 of the return. Reopening the right inputs accounted for the
lasting gain. Both methods ended with **76 of 80** receivers exact
versus 67 with ordinary search.

Only 54 receivers could try recall. All 54 accepted on a return.
**Four of 54 also accepted on a different rule**, including two
of nine on fresh layouts. Recall passed the planned comparisons,
including the pooled false acceptance limit. Use it for this clean
task when a return is plausible. The checks can be fooled.

[Compare individual scenes](/home/user/data/research/column/exp_00071/001_recall/comparison.html) · [Summary](/home/user/data/research/column/exp_00071/001_recall/summary.json) · [Histories](/home/user/data/research/column/exp_00071/001_recall/evidence.json)

## One parent and two checks

Follow [C70 Senders](../00070-rule-reset/README.md). Eight receivers
predict XOR of two among 24 independent fair inputs. The original
pair A uses adjacent positions in a ring. At scene 385 shift one
position forward to B. At 1,025 return to A, move one more position
to C, or stay on B. Both A and C share one input with B. A and C
share none. All branches see the same input scenes. No learner
sees a switch signal, sender roles or test outcomes.

After 128 keep four senders and six active pairs. Revise every
128 scenes through 1,408. Protect a fully consistent leader.
When a leader with 32 or more checks, all four patterns observed
and a consistent two-input rule first errs, clear sender counts.
Remember its index. Allow one more alarm and count reset when a
different trusted pair errs.

- **Reset** checks the leading pair and an ordinary challenger.
- **Probe** saves the first trusted ballot immediately before
  learning from its error. After alarm two it spends the next four
  challenger checks on this frozen parent and ignores the verdict.
  The active leader still predicts before feedback and learns.
- **Addresses** reinstates the saved inputs after four matches,
  keeping the second broken pair's inputs and filling spare slots
  from the current list by ID. Start the saved pair's votes empty.
  This control uses the archived votes to decide acceptance.
- **Recall** does the same with the original ballot, including
  counts, age and reserve. Ordinary competition picks the leader.
  No method teaches the parent from the four checks.

## A short advantage from votes, a longer one from inputs

Return errors across ten layouts. All live columns start at 1,025.
The first eight cover 640 predictions and all 512 cover 40,960.
The final test freezes learning on 20,480 fresh answers. Exact
requires the two correct sender IDs and all four XOR votes.

| Method | First 8 | First 32 | First 128 | All 512 | Final test | Exact |
|---|---:|---:|---:|---:|---:|---:|
| Reset | 318 | 1,251 | 4,938 | 11,552 | 1,629 | 67 |
| Probe | 322 | 1,249 | 4,931 | 11,507 | 1,629 | 67 |
| Addresses | 325 | 801 | 2,064 | 4,665 | 515 | 76 |
| Recall | 263 | 590 | 1,853 | 4,454 | 515 | 76 |

On each of eight C70 layouts and two fresh ones Recall made fewer
first-32 errors than each alternative. On fresh 7101 and 7102
it made 131 versus 248 Reset, 247 Probe and 166 Addresses.
It solved all 16 versus 13 for Reset. Across all layouts it
corrected 663 early answers relative to Reset and spoiled two.
On 2,361 early cases with strict votes for both, errors were
521 versus 1,156. Against Addresses, 80 of the 211 corrections
were on strict votes from both. Replacing tied or demoted Recall
votes by historical majority over all 512 would save 1,619 errors
and add 1,656. No substitution entered these scores.

At the branch 56 had saved A and 72 led with exact B. Their
overlap of 54 raised a second alarm within five scenes on Return.
All 54 accepted. The restored pair led immediately in 52, after
one more update in one and after two in one. It made **27,338
correct forecasts without error** after re-entry. The median delay
from the branch to sustained exact use was five updates with Recall
and 16 with Addresses. The remaining 26 receivers produced the
same predictions across methods, including all 515 final Recall
errors.

On **6501, receiver 4**, the parent S3 and S20 passed checks
1,026–1,029. Recall took five updates to recover stable predictions,
Addresses took 15 and Reset took 139. Live errors over 512 scenes
were four, seven and 67 respectively.

## When four checks are fooled

On Novel the new rule C shares no inputs with A. Four accidental
matches have probability 1/16 for independent fair scenes. The
observed rate was 2/45 on earlier layouts and 2/9 on fresh ones.
Pooled, 4/54 passed the predeclared limit of one in eight. Four
acceptances are too few to estimate the harm precisely.

| Novel | First 8 | First 32 | First 128 | All 512 | Final test | Exact |
|---|---:|---:|---:|---:|---:|---:|
| Reset | 317 | 1,221 | 4,715 | 11,614 | 2,010 | 64 |
| Probe | 321 | 1,236 | 4,718 | 11,618 | 2,010 | 64 |
| Addresses | 321 | 1,234 | 4,712 | 11,612 | 2,010 | 64 |
| Recall | 321 | 1,233 | 4,710 | 11,610 | 2,010 | 64 |

Diverting challengers cost Probe 15 early errors versus Reset.
Recall cost 12 early errors. The four false parents actually
predicted 227 times and missed 112. These are gross mistakes.
The same four receivers made 705 live errors with Recall versus
713 with Probe and 714 with Reset. On 6902, receiver 8, a false
recall cost three extra live errors. All methods made 104 final
errors there.

Recall beat Reset on equally weighted Return and Novel live
errors in each group. Stay had no second alarm. All methods
followed identical forecasts there with 266 live errors and all
80 exact by the end.

## Budget and checks

Each layout and branch used 24,576 pair calls, 270,336 sender
updates and 88 rankings per method. After the initial peak of
276 histories per receiver, six remain active. Reset remembers
an index. Each alternative can keep one extra frozen ballot,
including eight counts, four votes, age, reserve and status.
On each changing branch 216 parent checks displaced 216
challengers. In 49 of 54 decisions a parent needed one sender
outside the current shortlist, costing 196 such reads per branch.
This assumes access to those inputs on demand. Across 30 streams
[training CPU time](/home/user/data/research/column/exp_00071/001_recall/cpu.json)
was 24.21–24.69 seconds per method excluding digests, probes and
file writes.

CPU, Python 3.12.3, standard library. Plan `ba809b61`, open probes
only. Run `make run verify OUT=/tmp/c71-new` here with a fresh path.
BASE defaults to pinned C70. All methods matched its Senders
histories and scores through the state before revising at 1,024.
Sender counting now continues past 896.

Self-review by [independent reconstruction](../dev/check_pair_recall.py).
[43 tests](/home/user/data/research/column/exp_00071/tests-after.log) passed.
The [audit](/home/user/data/research/column/exp_00071/verify.log)
checked all alarms, 2,949,120 calls, 1,474,560 live and 2,703,360
frozen predictions. The [six-worker repeat](/home/user/data/research/column/exp_00071/compare.log)
matched four workers on evidence, summary and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00071/browser.log)
checked 4,320 selections at each of three widths.
[Totals](/home/user/data/research/column/exp_00071/metrics.log) · [Actual reuse](/home/user/data/research/column/exp_00071/details.log)

**Limit and proposed next test.** Every true pair here uses XOR.
The short head start might come from any confident XOR ballot.
Vary A and B independently between XOR and its complement. Restore
A's votes or B's signs with the same counts on A's inputs, keeping
the four checks identical. This test used clean feedback only.
