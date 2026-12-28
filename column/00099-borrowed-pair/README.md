# c/00099 · Can a contradiction tell a reader when to borrow a message?

**Complete · 2026-12-28** · Source `c/00099` (`da6f938b`) · [Plan](../tasks/00090-borrowed-pair.md) · [Runner](../dev/borrowed_pair.py) · [Reproduce](Makefile)

**Yes, but waiting costs practice.** After eight reports, test
error on tasks missing a grouping fell from **35.02% to 24.46%**
when a reader requested one bit from a neighbor after its first
contradiction. A random message at the same cost gave **29.49%**.
Opening the same chosen signal from the start gave **8.85%**.
No extra labels, replay or new lower tables were needed.

Across all 1,152 tasks, borrowing cut error from **11.40% to
9.49%**. On the 944 tasks that the old routes could already
express, it made **zero requests** and changed no practice or
test prediction. Waiting saved 12.97% of training calls against
early access, which gave **6.67%** error overall.

[Replay a request](/home/user/data/research/column/exp_00099/001_borrowed_pair/comparison.html) · [Scores](/home/user/data/research/column/exp_00099/001_borrowed_pair/summary.json) · [Evidence](/home/user/data/research/column/exp_00099/001_borrowed_pair/evidence.json)

## Where the missing bit came from

[C86](../00086-shared-pairs/README.md) learned two networks,
Demand and Shuffled, with eight readers per layout. Each
reader depends on four positions grouped into two pairs.
Its frozen senders compute the pair parities up to sign.
Its frozen upper table combines those messages with another
signed XOR.

On 35 of 48 readers the networks used different pairings.
[C91](../00091-crossed-pairs/README.md) combined their
messages to supply a third pairing. The other 13 readers
had the same pairing twice. Even there **every reader** had
a neighbor on that layout subscribed to a pair connecting
the two groups. Seven had one such pair, three had two and
three had three.

Use a directory of distinct pairs inside the reader's four
positions that another reader subscribes to. Every directory
also includes both old pairs. Sort by addresses, preferring
Demand then the smaller sender index for duplicate listings.
Only original senders see raw values.

Let **A** report ab and **B** report cd. Borrow **C** on ac.
Use the frozen Demand upper table three more times.

| Inputs | Output | Pair up to sign |
|---|---|---|
| A and C | D | bc |
| B and C | E | ad |
| D and B | F | bd |

The repeated position cancels in each call. Give the two
fresh readouts **C with F** and **D with E**. All 22 crossing
choices across the 13 directories supplied both missing
groupings on all 16 patterns. We supplied the address test
and wiring using knowledge of parity. The system learned
how to read and select the resulting messages.

## When to ask

Repeat [C88](../00088-transfer-pairs/README.md)'s 24 tasks per
reader. Each combines the parities of one of three pairings
using a rule with one rare output among four entries. Give
each learner the same distinct patterns and one correctness
bit after each guess. Recover the answer and update every
readout already receiving signals. No task identity, pairing
hint or future observations.

**Base** uses C91's routes. Predict from the table with the
fewest conflicts, summing the smaller count of zeros and ones
per entry. Prefer Demand, Shuffled, then the C91 composition
when present. A tied or unseen entry uses the overall majority
of reports to date and finally zero.

**Borrow** requests the first crossing pair when every Base
route has a conflict. This requires opposite reports at the
same message pair on each route. Start the two new readouts
empty. They get their first inputs on the *next* observation.
Keep Base until both have received a report. Compare conflicts
using each table's own observations. Prefer older routes on
ties, then C with F, then D with E. The new tables share the
overall fallback, with no votes from earlier patterns.

**Echo** requests a random redundant pair, **Blind** samples
the entire directory and **Across** samples only crossing
pairs. All three use Borrow's trigger and wiring. Average
uniformly over all possible choices, keeping one address for
the episode. **Early** uses Borrow's address from the first
observation on all 13 duplicate readers. All arms keep Base
on the other 35.

## Eight reports

Use all 12,870 practice subsets per task in increasing binary
order. Test on the other eight raw patterns. The middle columns
below cover the 208 tasks missing a grouping. Exact requires
all 16 answers right. Rare counts errors on the rarer label.
Calls count training lookups per observation in this group.

| Method | Error on all tasks | Error on missing | Live on missing | Exact on missing | Rare error on missing | Calls |
|---|---:|---:|---:|---:|---:|---:|
| Base | 11.40% | 35.02% | 37.96% | 0.00% | 87.69% | 6.00 |
| Echo | 11.10% | 33.36% | 38.19% | 0.00% | 88.02% | 7.95 |
| Blind | 10.40% | 29.49% | 37.56% | 14.12% | 78.89% | 7.95 |
| Across | 9.49% | 24.46% | 36.75% | 32.47% | 67.12% | 7.95 |
| Borrow | 9.49% | 24.46% | 36.76% | 32.47% | 67.12% | 7.95 |
| Early | 6.67% | 8.85% | 30.66% | 82.32% | 17.84% | 12.00 |

Borrow saved **2,260,104** errors in 21,415,680 answers on
missing tasks. It helped 1,185,100 practice sets and hurt
72,231. Echo improved over Base with fresh tables alone but
never solved all 16 rows. Across averaged 24.4601% against
Borrow's 24.4620%. The benefit came from finding a crossing
pair. There is no evidence for preferring the first one.

Flip C at test, keeping tables and choices fixed. This changed
4,177,648 answers and raised Borrow's error on missing tasks
to **36.51%**. The flip also exposed a limit of interpreting
changed forecasts. Echo's error actually fell to 28.90%
under the flip. The intervention tests reliance and can change
mistakes in either direction.

In [C94](../00094-asking-once/README.md), spending a ninth
report at random gave **36.04%** error on these missing tasks
and choosing by disagreement gave **38.64%**. Across all
tasks those policies did better at **9.40%** and **7.50%**.
C94 tests four separate patterns per offer. Averaging over
offers reproduces Base exactly before that extra report.
The label and computation budgets differ.

## Why late access fell short

Among 2,676,960 practice sets on missing tasks, **374,608**
never contradicted the old grouping. Borrow requested a
signal on **86.01%** of sets, including **237,040** where
the conflict came on the final observation. Requests left
a mean of 3.03 later reports. The table separates cases by
when the contradiction arrived. Different rows contain
different mixes of tasks and practice sets.

| Later reports | Sets | Base error | Borrow error | Early error |
|---|---:|---:|---:|---:|
| No request | 374,608 | 50.03% | 50.03% | 50.03% |
| 0 | 237,040 | 37.59% | 37.59% | 2.12% |
| 1 | 283,232 | 35.52% | 26.36% | 2.19% |
| 2 | 326,000 | 33.52% | 23.23% | 1.65% |
| 3 | 432,976 | 32.50% | 20.18% | 1.85% |
| 4 | 514,144 | 31.08% | 16.07% | 2.45% |
| 5 | 379,360 | 29.87% | 12.19% | 2.54% |
| 6 | 129,600 | 28.67% | 9.04% | 1.94% |

A new route served 16,522,496 test answers. Its chosen
entry had no observations on **7,125,888** of them. Error was
28.08% there and 10.91% on entries seen in later practice.
An [exploratory breakdown](/home/user/data/research/column/exp_00099/detail.log)
reconstructed each choice. Borrow selected the grouping
capable of solving the task on 1,296,008 practice sets. All
1,122,176 errors in those selections came from unseen entries.
In the other **769,304** new selections, both fresh tables fit
all their reports and priority chose the wrong grouping.

Try 8403, R5, 5 + 17 / 7 + 22, rule 0010, eight reports,
increasing order, **Fewer mistakes**. Inputs 0001 and 0010
produce the same local messages 00 but require opposite
answers. After report three, R5 borrows 5 + 22 from the
sender used by R2 and R3. Five later reports teach D with E.
This fixes all three test errors. Choose **More mistakes**.
The same trigger leaves both new tables with zero conflicts.
C with F wins the tie and adds one mistake.

## Order, cost and scope

Use a second fixed shuffle per subset and repeat on all 1,820
subsets of twelve, testing on four. These are finite averages
over 24 functions repeated across layouts. Only two orders
were tested. Sets share many observations.

| Reports and order | Borrow overall | Base on missing | Blind on missing | Borrow on missing | Early on missing | Flip C on missing |
|---|---:|---:|---:|---:|---:|---:|
| 8 increasing | 9.49% | 35.02% | 29.49% | 24.46% | 8.85% | 36.51% |
| 8 shuffled | 9.62% | 35.02% | 29.59% | 25.14% | 8.85% | 35.84% |
| 12 increasing | 1.63% | 41.37% | 23.77% | 8.20% | 0.27% | 45.05% |
| 12 shuffled | 2.20% | 41.37% | 24.51% | 11.35% | 0.27% | 42.31% |

Borrow beat Base on five layouts and tied on 8401 without
duplicates in both orders and budgets. All 768 old answers
per network remained correct with old-task access supplied.
The conflict trigger assumes clean reports. A false report
could request a signal unnecessarily.

Each request adds eight trainable entries, two conflict
counts and a subscription. On each later observation charge
one sender call, three frozen upper calls, two new readout
calls and ten additional bit deliveries. Serving a selected
new route needs six table calls against three for an original
route. The directory and static address comparisons are
supplied. Counts charge the borrowed sender even if another
reader could share that call.

Across all tasks at eight reports in increasing order,
Borrow used 2,302,352 requests and 6,965,136 later observations.
Base, Borrow and Early took 971,118,720, 1,012,909,536 and
1,163,859,840 training calls respectively. Test calls were
424,756,800, 474,324,288 and 480,013,248. Holding out the
new signal saved work but failed the equal-error criterion.
The batched runner caches frozen responses and shares common
training between arms. Training and freezing took 122.70 CPU
seconds and scoring 4.47 across both budgets and orders.
[CPU](/home/user/data/research/column/exp_00099/001_borrowed_pair/resources.json) · [Metrics](/home/user/data/research/column/exp_00099/metrics.log)

## Reproduce

Plan `d69b559d` preceded code. CPU, Python 3.12.3, NumPy 2.4.2.
Run `make run verify OUT=/tmp/c99-new` with pinned C86, C91
and C94. [Twenty-one tests](/home/user/data/research/column/exp_00099/tests-after.log)
passed before and after. Self-review used
[separate reconstruction](../dev/check_borrowed_pair.py)
to [verify](/home/user/data/research/column/exp_00099/verify.log)
all donors, signals, histories, choices and scores. A
[repeat](/home/user/data/research/column/exp_00099/compare.log)
matched summary, evidence and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00099/browser.log)
checked 52 aggregate views and 4,264 examples at three widths,
including 28,536 donor views at the largest width.
