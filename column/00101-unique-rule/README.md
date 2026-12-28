# c/00101 · When should a sender start serving its readers?

**Complete · 2026-12-28** · Source `c/00101` (`dcca5fc2`) · [Plan](../tasks/00092-unique-rule.md) · [Runner](../dev/unique_rule.py) · [Reproduce](Makefile)

**Release after the last competing rule fails.** This closed
all five [C93](../00093-ready-pairs/README.md) gaps without
replay. After 1,024 scenes, early release solved **382/384**
readers across old and fresh layouts. Waiting 256 lessons
solved 375. Test mistakes fell from **400 to 251** and live
mistakes fell from **94,080 to 56,975**.

**The advantage over direct prediction was temporary.** At
scene 640 the two-layer learner solved 368 readers and made
656 test errors. Direct readers starting on their own fourth
informative change solved 327 and made 1,191 errors. By scene
1,024 those direct readers solved **383**, made **zero** test
errors and had made fewer mistakes during practice on every
layout. All 251 remaining two-layer errors came from one
sender forced to choose between tied rules at the deadline.

[Trace the waits](/home/user/data/research/column/exp_00101/001_unique_rule/comparison.html) · [Scores](/home/user/data/research/column/exp_00101/001_unique_rule/summary.json) · [Evidence](/home/user/data/research/column/exp_00101/001_unique_rule/evidence.json)

## How a sender knows

Repeat C93's 24 walks and add 24 fresh ones, 10101–10124.
One random bit changes per scene among 24 raw inputs. On a
hidden ring of eight positions each neighboring pair computes
an indicator of one two-bit pattern, optionally inverted. Each
of eight shuffled readers predicts the XOR of two disjoint pair
outputs two places apart. Both layers start empty. Guess first,
then recover each answer from the guess and one correctness
bit. No lower labels, flip indices or repeated passes.

Count raw changes coinciding with each reader's answer changes.
The fourth distinct position completes that reader's support.
At the last announcement use [C86](../00086-shared-pairs/README.md)'s
request counts to pick a partition. Prefer the strongest weaker
pair, then the largest sum, then a fixed lottery. Share identical
pairs. All 384 input sets and groupings were right. Discovery
ended at scenes 101–427, always before the 768 timeout.

Each sender starts with five two-input functions, including
XOR, after removing constants, single-input rules and duplicate
complements. Its first subscriber reports one bit each scene
saying whether that reader's answer changed. If either input
changed, the other pair stayed fixed. Under the upper XOR
relationship the report then gives exactly the sender change.
Count disagreements with the transitions predicted by each
candidate. Choose the sign giving zero at the discovery
boundary. A four-entry reader vote table absorbs that sign.

- **Unique** freezes each sender as soon as only one rule has
  zero disagreements. At 256 lessons resolve any remaining
  uncertainty by fewest disagreements, then the C86 order.
  Broadcast from the following scene. Readers start when both
  senders serve them.
- **Barrier** uses the same sender rules and broadcasts but
  waits for every sender before starting any reader.
- **Fixed** gives all senders 64, 128 or 256 lessons and uses
  the same minimum and tie break.
- **Direct** starts a 16-entry raw table after shared discovery.
  **Local** gives each direct reader its own discovery boundary.
  Both start on the next scene. All methods guess zero before
  output practice and on tied votes.

## Evidence matters more than the number of lessons

For each layout rotate Unique's waits one through seven steps
around the eight sender pairs, ordered by shared raw positions.
Each rotation also permutes the reader edges. Every **Shift**
fit therefore matches the full distributions of sender teaching
and output practice, with waits assigned to different senders.
This retrospective control needs the Unique schedule.

At scene 1,024 each cohort has 192 readers, 98,304 recipient
answers and 196,608 live predictions. Solved requires the
right inputs, a visit to every output entry and a correct
function by enumeration. Shift rows average seven related fits.

| Method | C93 solved | Test errors | Live errors | Fresh solved | Test errors | Live errors |
|---|---:|---:|---:|---:|---:|---:|
| Unique | 192 | 0 | 29,536 | 190 | 251 | 27,439 |
| Barrier | 192 | 0 | 32,316 | 189 | 251 | 31,577 |
| Fixed64 | 172 | 2,674 | 33,432 | 158 | 4,372 | 32,178 |
| Fixed128 | 189 | 247 | 36,766 | 185 | 772 | 33,141 |
| Fixed256 | 187 | 113 | 48,884 | 188 | 287 | 45,196 |
| Shift mean | 115.29 | 11,095 | 43,677.14 | 107.14 | 11,840.86 | 42,278.29 |
| Direct | 191 | 0 | 25,182 | 189 | 35 | 21,823 |
| Local | 192 | 0 | 15,328 | 191 | 0 | 13,667 |

Unique beat every rotation on solved readers and frozen
errors in both groups. Shifts solved 96–145 readers on reused
layouts and 91–127 on fresh ones. They left 75–104 and 79–102
sender ties respectively. Fixed64 came within 115 output votes
of Unique across all layouts but left 73 ties. Fifty-three
readers covered every output entry with a wrong function.

**The separate test against Barrier failed.** Individual release
saved 6,918 live mistakes across the 48 layouts, improving
every layout. It recovered one more output example on 10101
but made exactly the same final test mistakes. The missing
entry had a correct default. Barrier alone closed C93's five
gaps on the reused layouts.

## Where the extra practice went

These are all seven missing output entries with Fixed256.
Indices start at zero. The two start columns give the first
scene when a vote was possible. Count visits to the missing
key during the original lesson window, then the subset seen
in time to learn with Unique. Both methods learned the same
lower tables. Only the evaluator looks back.

| Layout | Reader | Key | Fixed start | Unique start | Visits | Usable | First usable |
|---|---:|---|---:|---:|---:|---:|---:|
| 8402 | 4 | 01 | 647 | 433 | 8 | 8 | 465 |
| 8602 | 6 | 10 | 501 | 322 | 28 | 8 | 425 |
| 9305 | 1 | 11 | 581 | 377 | 2 | 2 | 438 |
| 9308 | 5 | 10 | 549 | 366 | 21 | 13 | 371 |
| 9309 | 3 | 11 | 600 | 391 | 42 | 42 | 410 |
| 10101 | 7 | 11 | 358 | 154 | 11 | 10 | 154 |
| 10112 | 3 | 11 | 516 | 329 | 24 | 11 | 372 |

All seven readers became fully solved. In the viewer try
**8402, reader 4**. Its senders froze at scenes 432 and 416.
The reader started at 433. All eight visits to 01 came after
that start and before the shared Fixed256 start.

**One forced choice.** On fresh layout **10105**, sender 5
observed 20 transitions at positions 10 and 12. From the
boundary at 146 through scene 402 it never saw input 11.
Both 0110 and 0111 explained every change. At the 256-lesson
cap it picked 0110, oriented to 1001. The true rule was 0111
up to sign. Both subscribers visited all four output entries
yet each was wrong on four of 16 assignments. Readers 3 and 4
made 130 and 121 recipient errors.

An [exploratory trace](/home/user/data/research/column/exp_00101/detail.log)
found 33 visits to 11 in discovery, before sender learning.
The first later disagreement came at scene **415**. The input
moved from 10 to 11 and the teacher's answer did not change.
That would have ruled out 0110. The learner had already
stopped taking lessons. Whether waiting longer only on a tie
would preserve the earlier gains is untested.

On the other 383 senders the first unique choice was correct
up to sign. Swapping the full message vector with an independent
donor gave both answers right on 92,213 of 92,406 disagreements.
Flipping one sender at a time changed 392,828 of 393,216
subscribed answers and none of 1,179,648 off-route answers.
All 47 layouts without the forced choice passed completely.

## How long did the direct comparison last?

Frozen results over 384 readers and 196,608 tests at each
checkpoint. The decision required both more solved readers and
fewer errors in each cohort separately.

| Scene | Unique solved | Errors | Direct solved | Errors | Local solved | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 45 | 68,124 | 3 | 67,173 | 17 | 37,467 |
| 384 | 186 | 24,091 | 37 | 30,011 | 102 | 14,299 |
| 512 | 307 | 3,689 | 158 | 8,927 | 249 | 3,735 |
| 640 | 368 | 656 | 284 | 2,539 | 327 | 1,191 |
| 768 | 380 | 270 | 352 | 750 | 367 | 367 |
| 896 | 381 | 279 | 371 | 310 | 378 | 150 |
| 1,024 | 382 | 251 | 380 | 35 | 383 | 0 |

Unique beat Direct at 384, 512, 640 and 768. It beat Local
only at **640**. There Unique solved 187 versus 169 on reused
layouts and 181 versus 158 on fresh ones. Errors were 69
versus 439 and 587 versus 752. Unique made fewer test errors
on 18 layouts, tied on 28 and lost on two. At 512 and 768
the pooled advantage concealed more errors on fresh layouts.

Even at 640, Unique had already made **56,830** live mistakes
against Local's **28,962**. At 1,024, Local computed all 384
functions correctly. One table, reader 3 on 10118, still
lacked raw input 1010. Direct had four incomplete tables.
Three defaults were right and the other cost 35 errors on
10115. Local saved 35,822 reader-scenes of waiting after
the fourth informative position.

## Cost and limits

The median sender wait was 36 lessons and the median reader
wait for both senders was 54. The last sender in each layout
took a median of 86. Across all layouts each method received
393,216 correctness bits. Unique added 73,843 output votes
over Fixed256 and used 80,922 fewer teaching bits. The earlier
senders made additional calls. One lookup per sender per
scene serves all subscribers, including those still waiting.

| Method | Raw bit reads | Teaching bits | Sender calls | Reader votes | Unused deliveries |
|---|---:|---:|---:|---:|---:|
| Unique | 2,692,928 | 17,382 | 289,210 | 282,131 | 14,158 |
| Barrier | 2,692,928 | 17,382 | 289,210 | 267,784 | 42,852 |
| Fixed64 | 2,692,928 | 24,576 | 282,016 | 282,016 | 0 |
| Fixed128 | 2,692,928 | 49,152 | 257,440 | 257,440 | 0 |
| Fixed256 | 2,692,928 | 98,304 | 208,288 | 208,288 | 0 |
| Direct | 3,305,344 | 0 | 0 | 306,592 | 0 |
| Local | 2,588,904 | 0 | 0 | 342,414 | 0 |

Unique delivered 578,420 sender bits and made 7,305 candidate
comparisons on 1,461 pair changes. It checked for a single
survivor after each teaching bit. Each shift used the same
sender calls, lesson count and reader votes. Actual changes
and comparisons varied. Shared discovery takes 192 counts
per layout and 28 bits for readiness, plus eight announcements
and eight go signals. Local uses eight three-bit counts and
no shared signal. A two-layer network adds 48 pair requests
and replies, 24 pair counters, 40 mismatch counters, initial
and previous pair states, plus 32 output margins and coverage.
Direct uses 128 output margins and coverage.

Charge 16 addressed release bits per layout for Unique or
Shift, or eight announcements and eight go bits for Barrier.
A shift also needs eight externally assigned eight-bit waits
encoded from zero. These counts assume synchronous delivery.
Fixed waits are known. A frozen two-layer network uses 64
binary table entries and 16 lookups per scene. Either direct
network uses 128 entries and eight lookups. Both have 32
input indices.

Training with logging and serving the recipients took 1.09
and 0.16 CPU seconds for Unique, 0.72 and 0.08 for Local.
These short timings are descriptive. [CPU](/home/user/data/research/column/exp_00101/001_unique_rule/resources.json) · [Metrics](/home/user/data/research/column/exp_00101/metrics.log)

These results assume isolated input changes, clean feedback,
four relevant positions per reader, a favorable pattern of
shared pairs and an upper XOR relation for teaching. They
do not establish that the release rule works under noise.

## Reproduce

CPU, Python 3.12.3. Plan `4987365b` preceded code. Run
`make run verify OUT=/tmp/c101-new` with pinned C93 data.
[Thirty-two tests](/home/user/data/research/column/exp_00101/tests-after.log)
passed before and after. Self-review used
[separate reconstruction](../dev/check_unique_rule.py)
to [verify](/home/user/data/research/column/exp_00101/verify.log)
all 672 fits, choices, votes, costs, schedules and probes.
Fixed256 and Direct reproduced C93 Ready on all prior layouts.
Each layout had 512 recipients and 512 donors disjoint from
one another and from practice. Across independently trained
layouts 157 distinct probes matched practice and 72 matched
another probe. No learned state crossed layouts.

A [repeat](/home/user/data/research/column/exp_00101/compare.log)
matched summary, histories and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00101/browser.log)
checked 112 aggregate rows, 5,376 reader views and 30,720
output entries at each of four widths.
