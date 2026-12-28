# c/00075 · Is one saved vote per pattern enough?

**Complete · 2026-12-28** · Source `c/00075` (`793638d8`) · [Plan](../tasks/00066-one-vote.md) · [Model](../dev/one_vote.py) · [Reproduce](Makefile)

**Yes, for these clean returns.** Starting with four votes matched
the full archive on every live forecast, including who led and who
challenged. It saved **304 mistakes** over relearning with the same
inputs. All the savings came within 32 scenes. By the end both
methods and relearning had solved 110 of 128 receivers.

**A wrong vote still hurts.** With deliberately inverted votes,
starting at one per pattern saved 3,734 live errors over full
confidence but cost 5,554 versus starting empty. All nine extra
failures had already corrected their votes and won the competition
before losing an input at the next revision.

[Compare live decisions](/home/user/data/research/column/exp_00075/001_one_vote/comparison.html) · [Summary](/home/user/data/research/column/exp_00075/001_one_vote/summary.json) · [Histories](/home/user/data/research/column/exp_00075/001_one_vote/evidence.json)

## Same verification, different confidence

Repeat the 12 layouts of [C73](../00073-borrowed-votes/README.md)
and add four fresh ones, 7501–7504. Each layout has 24 independent
fair bits and eight receivers. A uses adjacent inputs on a ring.
B shifts one position and C two. Assign each triple of XOR and
XNOR to one receiver in shuffled order. Train on A, switch to B
at 385 and branch at 1,025. Score before feedback through 1,536.
Only the active leader predicts. Learners receive binary correctness
without switch cues, true roles, signs or test outcomes.

Keep four inputs after 128 scenes. Revise them every 128 through
1,408, reserving a consistent leader's inputs if all four patterns
have appeared. When such a leader with at least 32 reports makes
its first error, save its pre-error table and reset sender counts.
A different trusted leader's first error resets them again and
replaces the next four challengers with checks of the frozen
parent. On four matches reinstate its inputs alongside the second
leader's. All methods use the same saved signs for verification.
The four reports add no votes to the parent.

- **Recall** restores the saved counts, age and reserve. **One**
  keeps only the four signs with the input IDs and initializes
  one vote per pattern. This starts age and reserve at four.
- **Borrow** and **BorrowOne** use the same respective counts
  with the second leader's signs. If A and B disagree this flips
  all signs after acceptance. **Addresses** starts empty.

## Return to A

Errors across 16 layouts. The first 32 scenes cover 4,096 answers
and all 512 cover 65,536. Each frozen test uses 32,768 fresh
answers. Exact requires the right final pair and all four votes.

| Method | First 8 | First 32 | First 128 | All 512 | Test after 8 | Test after 32 | Final test | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| One | 434 | 995 | 2,983 | 8,315 | 6,545 | 5,369 | 2,354 | 110 |
| Recall | 434 | 995 | 2,983 | 8,315 | 6,545 | 5,369 | 2,354 | 110 |
| Addresses | 503 | 1,299 | 3,287 | 8,619 | 15,290 | 5,369 | 2,354 | 110 |
| BorrowOne | 485 | 1,539 | 4,903 | 14,173 | 12,019 | 10,766 | 3,447 | 101 |
| Borrow | 500 | 1,590 | 5,854 | 17,907 | 13,049 | 11,393 | 4,277 | 95 |

At the switch, 88 had saved A and 108 led with exact B. All 85 in
the overlap checked and accepted A. The other 43 behaved identically
across methods. Saved ballots had 117–387 reports. One and Recall
led immediately in 79 cases and within three further updates in
the other six. All 85 led stably by update 12 versus 30 for
Addresses. Their first-32 errors were 260 versus 564.

One beat Addresses on all 16 layouts, correcting 246 answers in
the earlier group and 58 in the fresh group, spoiling none.
On 3,494 early predictions where neither vote tied it saved 117.
Ties predict zero. Substituting historical majority for every tied
or demoted One prediction across 512 scenes would save 3,300
errors and add 3,352.

## What if the restored signs are wrong?

Of the 85 acceptances, 42 had matching A and B signs and gave
identical histories for One and BorrowOne. On the 43 conflicting
acceptances, the cost of a wrong restoration persisted.

| Conflicting acceptances | First 32 | All 512 | Final test | Exact out of 43 |
|---|---:|---:|---:|---:|
| One | 128 | 128 | 0 | 43 |
| Addresses | 282 | 282 | 0 | 43 |
| BorrowOne | 672 | 5,986 | 1,093 | 34 |
| Borrow | 723 | 9,720 | 1,923 | 28 |

BorrowOne corrected 3,826 live forecasts versus Borrow and spoiled
92. It saved 2,988 net in 33 earlier conflicts and 746 in ten
fresh ones. All layouts improved over 512 scenes. The early
comparison lost one on 6602 and tied on 7302. On **6501, receiver
4**, Borrow needed 486 updates for lasting recovery versus 90 for
BorrowOne, 19 for Addresses and nine for One.

The complete wrong table predicted on A just once per conflict
with BorrowOne, versus 2,201 times in total with Borrow. By
the first revision after return, at 1,152, BorrowOne had corrected all four
votes in 41 cases and led correctly in 34. Even a corrected table
still had contradictory counts. It could never earn protection
while those counts remained. Of those 34 leaders, 26 lost an
input at that revision. Nine never regained access. This accounts
for every extra final failure versus Addresses. The treatment
changes vote margins, age and competitive priority together.

## When A does not return intact

**Novel** moves to C. Nine of 85 decisions falsely accepted A,
six of 67 earlier and three of 18 fresh. One used the exact old
table on ten live predictions and missed nine. Recall used it
231 times and missed 125. Across all receivers One corrected 61
forecasts versus Recall and spoiled 51, saving five net in each
group. Only 7102 lost over 512 scenes, by five. Early losses occurred on 6501
and 7102. One made one more live mistake than Addresses overall.
These few false matches offer limited evidence about risk.

| Novel | First 32 | All 512 | Final test | Exact |
|---|---:|---:|---:|---:|
| One | 1,940 | 20,140 | 3,813 | 98 |
| Recall | 1,941 | 20,150 | 3,813 | 98 |
| Addresses | 1,940 | 20,139 | 3,813 | 98 |
| BorrowOne | 1,932 | 20,128 | 3,813 | 98 |
| Borrow | 1,927 | 20,132 | 3,813 | 98 |

**Complement** returns to A's inputs with every answer reversed.
All 85 decisions missed all four checks. Rejection is automatic
for an exact saved table here. Recall alone sufficed because
the methods differ only on acceptance. It made 20,293 live and
4,475 final errors and solved 93 receivers. This branch gives no
evidence about recovery from a partially changed accepted table.

## Cost and checks

Each layout and branch cost 24,576 pair calls, 270,336 sender
updates and 88 rankings per method. Each receiver peaks at 276
pairs, then holds six active pairs and at most one archived pair.
After a transient full copy, One retains four signs in place of
the full ballot with eight counts, votes, age, status and reserve.
Borrowing adds four signs during verification. Each branch
displaced 340 challengers per method across layouts. In 77 of
85 decisions the checks needed an input outside the current four.
[Training CPU](/home/user/data/research/column/exp_00075/001_one_vote/cpu.json)
was 26.32–26.62 seconds per method on the shared 32 streams.

[Plan](../tasks/00066-one-vote.md) `0f3b1e3a` preceded source.
All decision thresholds passed in both groups. Use
`make run verify OUT=/tmp/c75-new` here with a fresh path and
pinned C73 as BASE. CPU, Python 3.12.3, standard library, open
probes only. [52 tests](/home/user/data/research/column/exp_00075/tests-after.log)
passed. [Self-review](../dev/check_one_vote.py) independently
[reconstructed](/home/user/data/research/column/exp_00075/verify.log)
all 4,325,376 calls, 2,162,688 live and 3,964,928 frozen predictions,
costs and decisions. Three original methods matched C73 on all
24 earlier streams. A [six-worker repeat](/home/user/data/research/column/exp_00075/compare.log)
matched four workers on evidence, summary and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00075/final-browser.log)
verified 6,912 selections at each of three widths.
[Totals](/home/user/data/research/column/exp_00075/final-metrics.log) · [Vote use](/home/user/data/research/column/exp_00075/details.log) · [Evictions](/home/user/data/research/column/exp_00075/mechanism.log)

**Proposed next test.** Change just one entry of A's truth table.
Measure false verification and how often a corrected leader
loses its inputs. Test separating the initial guesses from the
real observations used to decide protection.
