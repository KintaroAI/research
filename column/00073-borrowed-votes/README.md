# c/00073 · Does a returning pair need its own votes?

**Complete · 2026-12-28** · Source `c/00073` (`d1117d97`) · [Plan](../tasks/00064-borrowed-votes.md) · [Model](../dev/borrowed_votes.py) · [Reproduce](Makefile)

**Restore the saved votes when the rule returns.** On pairs where the
two learned rules disagreed, Recall made **351 errors** in the first
32 scenes versus 813 for borrowed votes at identical confidence and
475 for relearning from empty votes. Starting empty caught up by
scene 32. Borrowing the opposite rule left 13 additional receivers
unsolved at the end. Matching rules gave identical histories.

**Use the four checks before reopening.** When the new rule was
different, reopening regardless of the verdict made 409 more live
errors. The comparison passed in both groups, but only by three
errors on the two fresh layouts. Four cases where reopening removed
a useful pair accounted for 354 of the 409. This evidence for
screening is narrower than the evidence for restoring the right votes.

[Compare decisions](/home/user/data/research/column/exp_00073/002_borrowed/comparison.html) · [Summary](/home/user/data/research/column/exp_00073/002_borrowed/summary.json) · [Histories](/home/user/data/research/column/exp_00073/002_borrowed/evidence.json)

## Separate the saved rule from its confidence

[C71](../00071-pair-recall/README.md) used XOR everywhere. Here each
of eight receivers in a layout gets one of the eight triples of XOR
and XNOR for pairs A, B and C, assigned in shuffled order. XNOR
predicts one for equal bits. Rules are balanced independently. Inputs
remain 24 independent fair bits. Each target uses two adjacent
originals in a ring. B shifts one position forward from A, C one
more from B. No learner sees true input roles, rule assignments,
timing cues or probe outcomes.

Start with A. Switch to B at 385. At 1,025 either return to A,
move to C (Novel) or stay on B. All branches use the same scenes.
After 128 keep four senders and six active pairs. Revise every
128 scenes through 1,408, protecting a fully consistent leader.
The first error of a leader with a consistent two-input rule, at
least 32 observations and all four patterns seen clears sender
counts. A different trusted leader's first error clears them again.
Each receiver checks two pairs per scene. Only the active leader
predicts, before feedback.

- **Reset** keeps ordinary challengers. The other five methods
  save the first trusted leader's ballot before updating it on
  its mistake. After alarm two, replace the next four challenger
  checks with this frozen pair. The active leader keeps predicting
  and learning.
- **Probe** ignores the result. **Blind** always reinstates the
  saved pair and votes after all four checks.
- **Recall** reinstates the saved pair and votes on four matches.
  **Addresses** takes the identical decision with an empty ballot.
  **Borrow** takes that decision using the saved table for checks,
  then transfers the second leader's pre-error signs onto A's
  inputs. Reverse the two counts within each pattern whose sign
  differs. Keep observation totals, absolute margins, age, reserve
  and priority fixed. No method forces the next winner.

## Actual returns

Errors across 12 layouts and 96 receivers. The first 32 scenes
cover 3,072 predictions and all 512 cover 49,152. Each frozen test
uses 24,576 fresh answers. Exact requires the right pair and all
four correct votes at 1,536.

| Method | First 8 | First 32 | All 512 | Test after 8 | Test after 32 | Final test | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reset | 393 | 1,499 | 14,783 | 12,128 | 11,708 | 2,963 | 73 |
| Probe | 389 | 1,507 | 14,800 | 12,235 | 11,720 | 2,963 | 73 |
| Addresses | 381 | 944 | 5,919 | 11,287 | 3,560 | 1,574 | 84 |
| Borrow | 377 | 1,160 | 13,254 | 9,169 | 8,141 | 3,259 | 71 |
| Blind | 324 | 698 | 5,673 | 4,591 | 3,560 | 1,574 | 84 |
| Recall | 324 | 698 | 5,673 | 4,591 | 3,560 | 1,574 | 84 |

On the ten C71 layouts Recall made 607 first-32 mistakes versus
1,235 for Reset. On 7301 and 7302, both fresh, it made 91 versus
264. Recall beat Reset and Probe on early and full live errors
in both groups. It corrected 803 early answers and spoiled two
versus Reset. Replacing every tied or demoted Recall vote by
historical majority over 512 scenes would save 2,221 errors and
add 2,191. The reported predictions use the original votes.

At the branch 69 receivers had saved A and 81 led with exact B.
Their overlap of 67 checked and accepted A on return. The others
made identical predictions across methods. Split all 96 by the
assigned rules, including those unable to recall.

| Return subset | Receivers | Accepted | Recall first 32 | Borrow first 32 | Addresses first 32 | Recall final | Borrow final |
|---|---:|---:|---:|---:|---:|---:|---:|
| Matching | 48 | 34 | 347 | 347 | 469 | 383 | 383 |
| Conflicting | 48 | 33 | 351 | 813 | 475 | 1,191 | 2,876 |

Of 33 conflicting re-entries, 27 were on earlier layouts and six
on fresh ones. Across the eight fresh receivers assigned conflicting
rules, Recall made 53 first-32 errors, Borrow 139 and Addresses 76.
Over all conflicts, Recall corrected 462 early mistakes and
spoiled none versus Borrow. On 956 early strict votes **among
the 33 re-entries** it made 85 mistakes versus 511. Those 33 all
reached stable correct use under Recall in 5–12 updates versus
12–27 with Addresses. With Borrow, only 20 solved by the end.
Eight lost access to an input and five still had access but lacked
the correct leader and votes.

The borrowed signs were exactly wrong on 1,864 forecasts from
the reinstated inputs. Demoted leaders still made 1,579 of those
forecasts when competing pairs also struggled. On **6501, receiver
4**, 260 old reports supported XNOR. Borrow turned them into 260
reports for XOR. Despite retaining access throughout, it took 486
updates to settle, versus nine with Recall and 19 with Addresses.
The three methods made 364, four and eight live mistakes.

## What did screening buy?

On Return, Blind and Recall had identical histories. On Novel the
target pair C shares one input with B, just as A does. It shares
none with A. Each method saw the same input sequence as on Return.

| Novel | First 32 | All 512 | Final test | Exact |
|---|---:|---:|---:|---:|
| Reset | 1,468 | 14,967 | 2,786 | 74 |
| Probe | 1,470 | 14,972 | 2,786 | 74 |
| Addresses | 1,462 | 14,968 | 2,786 | 74 |
| Borrow | 1,452 | 14,963 | 2,786 | 74 |
| Blind | 1,455 | 15,382 | 2,924 | 73 |
| Recall | 1,461 | 14,973 | 2,786 | 74 |

Recall falsely accepted six times in 67 decisions, below C71's
one-in-eight limit. Those six came from 54 earlier decisions.
None occurred in 13 fresh ones. The six saved rules made 184
forecasts of which 96 were wrong. On Novel, Recall made six more
live errors than Reset and one more than Probe. The overall
advantage over Reset came from genuine returns.

Against Blind, Recall corrected 1,119 live predictions and spoiled
710. Four rejected re-entries would have displaced a needed input.
On **7102, receiver 6**, Blind dropped S24. It never settled on C.
Recall settled after 18 updates, saving 233 live errors and 138
on the final test. The live margin favored Recall by 406 on
earlier layouts and three on fresh ones. On fresh layout 7301
alone, Blind won by 20. The first 32 Novel scenes also favored
Blind by six across layouts. The measured benefit emerged later.

Stay raised no second alarms. Every method made 934 live errors
and solved all 96 receivers by the end.

## Budget and checks

Each layout and branch used 24,576 pair calls, 270,336 sender
updates and 88 rankings per method. After the initial peak of
276 histories per receiver, six remain active. Each method except
Reset can store one extra ballot, including eight counts, four
votes, age, reserve and status. Borrow also holds B's signs for
four scenes. Each changing branch displaced 268 challenger calls
for each method using the parent. In 62 of 67 decisions one
additional sender outside the current four was read on each check.
[Training CPU time](/home/user/data/research/column/exp_00073/002_borrowed/cpu.json)
was 29.25–29.97 seconds per method across 36 streams, excluding
digests, probes and file writes.

CPU, Python 3.12.3, standard library. Plan `042b679e` preceded source
`74928dec`. Correcting a viewer caption and starting one scene later
in `d1117d97` left the [evidence unchanged](/home/user/data/research/column/exp_00073/match.log).
Run `make run verify OUT=/tmp/c73-new` here with a fresh path.
BASE defaults to pinned C71. Its four original methods reproduced
the all-XOR receiver's histories and scores on every earlier layout
and branch. Open probes only.

Self-review by [independent reconstruction](../dev/check_borrowed_votes.py).
[48 tests](/home/user/data/research/column/exp_00073/tests-after.log) passed.
The [audit](/home/user/data/research/column/exp_00073/002.log)
rebuilt borrowed ballots from the archived observation totals
and the second leader's votes. It checked 5,308,416 calls, 2,654,208
live and 4,866,048 frozen predictions. The [six-worker repeat](/home/user/data/research/column/exp_00073/compare.log)
matched four workers on evidence, summary and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00073/final-browser.log)
checked 8,640 selections at each of three widths.
[Totals](/home/user/data/research/column/exp_00073/final-metrics.log) · [Actual use](/home/user/data/research/column/exp_00073/final-details.log) · [Displacements](/home/user/data/research/column/exp_00073/final-mechanism.log)

**Limit.** The conflicting rules disagree on every pattern.
The borrowed counts are deliberately as confident as the original
ones. These results leave open how little confidence a correct
saved table needs. **Proposed next test** · Give each restored
pattern one vote of the saved sign. Price false recalls and
recovery when the same inputs return with a changed rule.
