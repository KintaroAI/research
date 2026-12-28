# c/00111 · When should a reader ask for raw inputs?

**Complete · 2026-12-28** · Source `c/00111` (`78a8cdab`) · [Plan](../tasks/00102-request-input.md) · [Runner](../dev/request_input.py) · [Reproduce](Makefile)

**Request the raw history when every frozen candidate
contradicts practice.** On 96 fresh layouts this prompted
84 requests. All 84 tasks became exact, cutting held
errors from 4,146 to 1,486. Blind requests at identical
cost averaged 3,337.79 errors. Starting a new raw reader
without replay raised errors to 6,298.

**Only three fresh layouts triggered requests.** The other
93 had no broken detectors. Four impossible tasks on one
of the three affected layouts stayed consistent through
all 36 reports. Keeping enough history to act on a conflict
cost up to 612 bits per task, even when unused.

[Follow a request](/home/user/data/research/column/exp_00111/001_request_input/comparison.html) · [Scores and choices](/home/user/data/research/column/exp_00111/001_request_input/summary.json) · [Practice histories](/home/user/data/research/column/exp_00111/001_request_input/evidence.json)

## What comes back with a request?

A reader sees eight frozen signals in shuffled order.
Each was trained to detect one pattern of two neighboring
raw bits, up to sign. A new task depends on the true outputs
of two disjoint detectors never paired during the original
training. Neither their identities nor the gate is given.

Train [C107 Last](../00107-context-bits/README.md) from
scratch and freeze both layers. Use [C109](../00109-recombine-detectors/README.md)'s
12 new pairs per layout and eight nonlinear gates per pair.
As in [C110](../00110-request-examples/README.md), predict
before receiving a correctness bit. Recover the answer and
count mistakes for each candidate. Predict with the first
minimum in fixed random order.

Practice on 32 distinct assignments to the ring's eight
bits. From a separate pool of 32 unlabeled rows, buy four
reports without replacement. Each time, choose a row that
divides the current leaders' predictions as evenly as
possible. Break ties with a fresh random row order shared
across policies. Test on the other 192 assignments.

**Stay** keeps trying 28 pairs of frozen messages and
eight gates, 224 rules. **Always** receives eight raw
pair patterns instead, in the same order. It also tries
four exceptional patterns per detector, 3,584 rules.

**Request** starts with Stay. After report 32 and each
additional report, ask whether every rule has made a
mistake. At the first such event, switch once to raw pairs.
Receive the two raw bits per wire for every paid observation
on this task. Replay them with the answers already recovered.
Fit Always's rules and use the remaining reports on questions
chosen by this new reader. A switch after report 36 gets
history only. This requires explicit memory of experience.

- **Blind** shuffles the actual switch times across the
  96 tasks on each layout, including no switch. Compute
  its exact expectation by weighting each possible timing
  on each task by its frequency. This matches requests,
  messages, raw access, replay, scans and total reports.
  It even preserves which layouts need help.
- **Fresh** switches on the same evidence and starts
  with empty counters. Only subsequent observations teach
  the replacement reader. It uses its first candidate if
  no reports remain.
- **Majority** keeps Stay's practice. After a contradiction
  it deploys the most frequent observed answer, with zero
  on ties. This costs no extra inputs. The 32-report rows
  freeze immediately after initial practice and any request
  or fallback, with no extra questions.

## Fresh layouts

Seeds 11101–11196 give 9,216 tasks and 1,769,472 held
answers. Exact requires all 256 predictions correct,
accepting any grouping. Unseen errors use the 17,664
held rows whose four relevant raw bits never appeared
together in practice or the entire offer. Live errors
count actual mistakes before each paid report. Blind
expectations are rounded to two decimals.

| Reader | Exact | Held errors | Unseen errors | Live errors | Requests |
|---|---:|---:|---:|---:|---:|
| Request | 9,129 | 1,486 | 760 | 33,682 | 84 |
| Stay | 9,045 | 4,146 | 760 | 33,745 | 0 |
| Blind | 9,068.92 | 3,337.79 | 760 | 33,736.71 | 84 |
| Fresh | 9,045 | 6,298 | 760 | 33,832 | 84 |
| Majority | 9,045 | 5,278 | 760 | 33,745 | 0 |
| Always | 8,879 | 5,845 | 1,252 | 47,919 | 0 |
| Request32 | 8,121 | 19,402 | 954 | 32,522 | 84 |
| Stay32 | 8,042 | 22,239 | 954 | 32,522 | 0 |
| Majority32 | 8,042 | 23,160 | 954 | 32,522 | 0 |

**The registered comparison passed.** Request gave more
exact functions and fewer held errors than Stay and Blind.
It passed both tests against Fresh and Majority too. The
two measures improved on the same three layouts and tied
on 93 against each control. Every lead survived omitting
any one layout. Eight gate trials share each stream, so
the 84 corrections do not represent independent replications.

Of Blind's 84 requests, an expected 56.33 went to tasks
that Stay could solve. Blind gained 27.67 exact functions
on impossible tasks and lost 3.75 on solvable ones.
Request lost none. It preserved the full Stay path on
all 9,132 tasks without requests.

**Request also beat Always under the work criterion.** It
solved 250 more functions with 4,359 fewer errors and
92.9% less candidate work. Across layouts it won 73 and
lost four on exact functions. On errors it won 75 and
lost four. Other layouts tied. Both advantages survived
deleting any one layout. Always still solved 23 individual
tasks Request missed, against 273 in the other direction.

## Where the decision failed

Only the evaluator knows which tasks Stay can solve.
Initial and late refer to the first contradiction at
report 32 and reports 33–36. Silent tasks are impossible
for Stay but remain consistent through report 36.

| Subset | Tasks | Request exact | Errors | Stay exact | Errors | Always exact | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| possible | 9,128 | 9,045 | 1,382 | 9,045 | 1,382 | 8,791 | 5,845 |
| initial | 84 | 84 | 0 | 0 | 2,660 | 84 | 0 |
| late | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| silent | 4 | 0 | 104 | 0 | 104 | 4 | 0 |

All 84 fresh requests occurred at the first decision.
Replay alone solved 79 immediately. After switching at 32,
the new reader has the same candidate counts as Always.
The next four questions solved the remaining five. Fresh
without replay solved none of those 84 and made 4,812
held errors on them.

- **11117, senders 1 and 4, gate 1000.** At 32 the unique
  best frozen rule already had a mistake. Replaying past
  inputs produced one exact raw rule. Without replay 169
  candidates still tied after four questions. Stay made 39
  held errors and Fresh made 90.
- **11175, senders 3 and 6.** On four gates the first
  question narrowed two perfect fits to one. That survivor
  passed the next three reports and still missed 26 held
  rows each. Always solved all four tasks. A contradiction
  proves the current rules inadequate under clean feedback.
  A perfect practice record can hide a missing signal.

**No strict unseen row tested a fresh switch.** Every one
of the 16 relevant raw patterns had occurred by the end
of the offer on these tasks, often without an answer.
In a [post hoc coverage check](/home/user/data/research/column/exp_00111/coverage.log),
60 switched tasks had patterns whose answers neither Stay
nor Request had purchased. On the 1,282 held rows with
those patterns, Stay missed 254 and Request missed zero.
This subset depends on the choices of both policies.

## Two previously studied groups

Repeat on the earlier and later groups from C110, 48
layouts each. The original Search and Scratch paths,
including the first 32 guesses, all four choices and
their predictions, matched C110.

| Reader | Earlier exact | Errors | Later exact | Errors |
|---|---:|---:|---:|---:|
| Request | 4,549 | 946 | 4,562 | 796 |
| Stay | 4,477 | 3,287 | 4,494 | 2,765 |
| Blind | 4,492.79 | 2,808.88 | 4,508.79 | 2,322.21 |
| Fresh | 4,477 | 5,292 | 4,495 | 4,743 |
| Majority | 4,477 | 4,544 | 4,494 | 3,738 |
| Always | 4,429 | 3,016 | 4,437 | 3,084 |

Earlier, 76 requests produced 72 exact corrections.
On 10105, pair 2 and 6, gate 0010, the reader switched
from four tied rules with one mistake each. Three raw
rules still fit every answer after four more questions.
The chosen one increased held errors from 15 to 28. This
was the single regression in held errors against Stay
across both known groups.

Later, 60 initial requests and eight late ones all solved
their tasks. On 10707, pair 3 and 7, gate 1000, offer 24
contradicted the sole perfect fit after report 35.
Replaying 35 rows left two candidates. Offer 26 separated
them, removing all 20 held errors. This was the case
where C110's stopping rule would have bought no reports.

## What it costs

Each 36-report policy used 331,776 correctness bits on
the fresh group. A request requires a history buffer even
on tasks where it never fires. Each paid observation before
switching costs 16 bits at the sender side for the eight
patterns and one recovered answer bit at the reader. With
paid order implicit this reaches **612 bits per task**.
Question masks and ordering are separate. Only requested
histories are transmitted. The table includes those raw
bits in received traffic. Replayed counts observations.

| Reader | History bits written | Signal bits | Raw bits | Replayed | Candidate work |
|---|---:|---:|---:|---:|---:|
| Request | 5,634,480 | 4,697,088 | 86,016 | 2,688 | 536,234,496 |
| Stay | 0 | 4,718,592 | 0 | 0 | 470,679,552 |
| Blind | 5,634,480 | 4,697,088 | 86,016 | 2,688 | 536,234,496 |
| Fresh | 0 | 4,697,088 | 43,008 | 0 | 516,966,912 |
| Always | 0 | 0 | 9,437,184 | 0 | 7,530,872,832 |

Work counts one unit per candidate prediction, counter
update or candidate entry scanned for disagreement, including
masked entries. This excludes minimum searches, logging,
raw reads and memory overhead. The simulator computes the
counterfactual branches separately from the logical cost
of running one policy. Timings cover the whole simulation.

Request used 13.9% more candidate work than Stay.
Each fresh switch retrieved 512 historical raw bits and
opened the 32-row pool in raw form for another 512. The
offer cache grew from 7,168 to 114,688 prediction bits
on those tasks. At deployment 84 tasks use two raw pair
tests and a gate. The others use two frozen messages and
a gate. Each layout also retains 64 original table bits,
excluding addresses. Training the original detectors and
readers took 786,432 old reports across fresh layouts.

**Retention.** Old tables and forecasts matched before
and after transfer. Among 768 fresh detectors, 764 were
correct up to sign. Of 768 original reader functions, 754
were exact. Old test errors remained 613 in 393,216
answers. The comparison assumes supplied raw groupings,
task boundaries, stationary gates and exact feedback.

**Next test, untried.** Shorten the raw history and check
whether the same requests still help. Keep the same
detector bank and report budget and charge for every
retained observation.

## Reproduce

CPU, Python 3.12.3, NumPy 2.4.2. Plan `3d4d0896` preceded
code. The [first attempt](/home/user/data/research/column/exp_00111/attempt-151cf35c/run.log)
stopped before scoring because it expected a nested object
in C110's list of histories. The corrected reader and checker
include a regression test through C109 and C110. The registered
policies and decisions were unchanged.

With the pinned C110 archive, run
`make run verify OUT=/tmp/c111-new` from this directory.
[All 67 experiment tests](/home/user/data/research/column/exp_00111/tests-after.log)
passed before and after. The shared smoke target at this
source revision had the separate issue recorded in C109.
Self-review by [separate reconstruction](../dev/check_request_input.py)
[verified all 18,432 tasks](/home/user/data/research/column/exp_00111/verify.log)
including old training, known trajectories, request histories,
new choices and budgets. A [repeat](/home/user/data/research/column/exp_00111/compare.log)
matched scores, histories and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00111/browser.log)
checked all aggregate controls at three widths and every
request.

[Metrics](/home/user/data/research/column/exp_00111/metrics.log) · [Cases](/home/user/data/research/column/exp_00111/detail.log) · [CPU](/home/user/data/research/column/exp_00111/001_request_input/resources.json) · [Source hashes](/home/user/data/research/column/exp_00111/source.sha256) · [Result hashes](/home/user/data/research/column/exp_00111/results.sha256)
