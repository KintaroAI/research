# c/00107 · Can a sender learn from the last visit to each context?

**Complete · 2026-12-28** · Source `c/00107` (`7cfbe32b`) · [Plan](../tasks/00098-context-bits.md) · [Runner](../dev/context_bits.py) · [Reproduce](Makefile)

**Yes.** On 48 fresh walks, comparing separated observations
corrected **14** wrong sender choices and lost none against
using adjacent observations alone. With the same packets,
memory accesses and candidate checks, solved readers rose
from **344 to 371 of 384** and test errors fell from **2,152
to 446**.

**This is memory of experience.** Last uses 16 bits per
sender to retain four input and answer records, plus 11 bits
of learning state. A full table identified six more rules
uniquely and gave identical fresh predictions with fewer rule
checks. Direct raw lookup still led with **383 solved and 21
test errors**. The true input pairs and routes were supplied.

[Inspect the records](/home/user/data/research/column/exp_00107/001_context_bits/comparison.html) · [Scores](/home/user/data/research/column/exp_00107/001_context_bits/summary.json) · [Histories](/home/user/data/research/column/exp_00107/001_context_bits/evidence.json)

## What the sender remembers

Keep [C105](../00105-visible-changes/README.md)'s 48 walks.
Add two fresh groups of 24, A at seeds 10701–10724 and B at
10725–10748. A walk starts at 24 random bits. One bit flips
per step through scene 1,024. Eight neighboring pairs on a
ring each detect one two-bit pattern up to sign. Each of eight
shuffled readers takes two disjoint pairs two places apart.
Its answer detects a particular message combination, also up
to sign. Use each of the eight such upper gates once per walk.

Both layers start empty. Each reader predicts, receives one
correctness bit and recovers its answer. Through scene 512
each sender reads its own two raw inputs. Its first subscriber
by reader index sends the two raw bits of the other pair and
the recovered answer. This partner pattern is the context.
No lower labels, hidden rules or flip indices enter training.

**Last** reads one of four slots indexed by context. Each
holds a validity bit, two bits for the sender's old input
and one old teacher answer. If the sender input differs
from the saved one, compare the answers. Overwrite this slot
on every visit. The comparison can span many intervening
scenes and both sender inputs may have changed.

- Different answers prove the sender changed and this reader
  can distinguish both sender states in this context. Set its
  witness bit.
- Equal answers count as no change only after this proof.
  Otherwise the gate could have hidden a change.

Remove any of five genuine two-input rules modulo sign that
contradict an accepted comparison. At 512 take the first
survivor in [C86](../00086-shared-pairs/README.md) order and
orient its sign to zero on the first input. From 513 each
reader votes on the two frozen messages. Ties, missing entries
and guesses before practice give zero.

## Did comparing across gaps help?

**Adjacent** reads and overwrites the same records. It makes
the same candidate checks but discards their effect when the
partner pattern differed on the preceding scene. This
reproduced C105 Visible on the old walks. **First** always
compares with the earliest record. **Changes** uses Last but
skips equal answers. **Known** uses only adjacent answer
changes and excludes lower XOR in advance. **LastKnown**
adds returns to Known.

**Pattern** stores every distinct raw quartet and teacher
answer. At 512 it re-examines these observations. Within
each context showing both answers, use every unordered pair
of distinct sender inputs. **Direct** and **Late** predict
by raw quartet lookup from scene one and 513 respectively.

Each fresh group has 192 senders, 192 readers and 98,304
test answers from 512 unseen recipients per walk. Unique
counts senders with only one surviving rule at 512. Right
includes correct choices on ties, up to sign. At 1,024 a
solved reader must have visited all output entries and
predict all 16 assignments correctly.

| Method | A unique | Right | Solved | Errors | B unique | Right | Solved | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Last | 185 | 190 | 184 | 303 | 188 | 191 | 187 | 143 |
| Adjacent | 174 | 183 | 171 | 1,028 | 177 | 184 | 173 | 1,124 |
| First | 186 | 190 | 184 | 303 | 188 | 190 | 185 | 209 |
| Changes | 128 | 180 | 166 | 1,742 | 133 | 177 | 159 | 1,748 |
| Known | 167 | 179 | 163 | 1,341 | 158 | 176 | 159 | 2,081 |
| LastKnown | 185 | 190 | 185 | 264 | 183 | 188 | 181 | 455 |
| Pattern | 189 | 190 | 184 | 303 | 190 | 191 | 187 | 143 |
| Direct | — | — | 191 | 21 | — | — | 192 | 0 |
| Late | — | — | 164 | 418 | — | — | 171 | 483 |

**The main comparison passed.** Last improved all four
measures against Adjacent in both groups. Each lead survived
removing any single walk. In A it solved more readers and
made fewer errors on seven walks, tying on 17. In B the
counts were five and 19. It also beat Changes and Known
under the same rule. It beat Late on solved readers and errors
in both groups.

**Last had no consistent lead over First or LastKnown.**
First uniquely identified one more sender in A. On 47 fresh
walks First and Last made identical forecasts. LastKnown
solved one more reader and made 39 fewer errors in A.
Pattern identified 379 senders uniquely against Last's 373.
It chose exactly the same 384 tables after ties, including
three wrong ones. All fresh test, live and intervention
predictions matched.

## Which observation changed the decision?

Among 8,352 fresh comparisons across gaps, the median gap
was 31 scenes. Both inputs differed on 2,157 comparisons.
There were 2,027 answer changes and 1,621 trustworthy
silences. The other 4,704 silences taught nothing. Across
gaps 265 comparisons removed at least one candidate.
Witnesses acquired across gaps made another 179 adjacent
silences usable.

All 14 corrections reached a unique answer. Thirteen
displaced the wrong candidate on a return. For the other
one inspect **10716, sender 5**. At scenes 384 and 408,
under partner 01 the input moved from 00 to 11 and the
answer changed. That proved sensitivity. At 412 and 413
the input moved from 11 to 10 with no answer change.
Last now had enough evidence to choose 0111. Adjacent still
had all five candidates. Reader 7's 89 test errors vanished.
Reader 5 still missed one output entry and made 35 errors.

**The three remaining wrong rules were ambiguous.** On 10707
and 10733, sender 3 had all five candidates left. On 10724,
sender 2 still had 0110 and 0111. Even retaining every
quartet and teacher answer through 512 left the same options
when enumerating all partner and upper tables. Each gate was
sensitive to its sender under just one partner pattern. On
10707 and 10733 no comparison ever showed this sensitivity.
This limit applies to one teacher and this window.

The six affected readers made 335 errors despite visiting
every output entry. Seven more lacked an entry with correct
senders. Four defaults were right and the other three cost
111 errors. Last computed 375 correct functions and solved
every reader on 38 fresh walks. Direct missed only raw
combination 0100 on 10703, reader 1.

### Two old cases

Across C105's layouts Last corrected six of ten wrong senders,
five with a unique fit. Solved readers rose from 358 to 370
and test errors fell from 1,050 to 577. Pattern solved 375
with 222 errors. The [traces](/home/user/data/research/column/exp_00107/detail.log)
show why it sometimes helped.

- **10510, sender 3.** At scene 3 reader 1 showed sensitivity
  under partner 01. At 85 that pattern returned. The last
  visit at 14 had input 01, now it was 11. Both answers
  were zero. This left only 0111. Readers 1 and 7 lost all
  139 errors.
- **10105, sender 6.** At 49 and 55 reader 3 stayed silent
  as the input moved between 01 and 11 under partner 10.
  Sensitivity became clear at 57. Last had overwritten the
  11 example. The tie between 0110 and 0111 cost 138 errors.
  Pattern kept the example and picked 0111 correctly.

## Timing and cost

Fresh checkpoints show the number of uniquely identified
rules through 512, then solved readers and errors.

| Scene | Last unique | Adjacent | First | Pattern |
|---:|---:|---:|---:|---:|
| 64 | 77 | 56 | 91 | 122 |
| 128 | 186 | 131 | 217 | 248 |
| 256 | 325 | 282 | 332 | 350 |
| 384 | 363 | 326 | 366 | 375 |
| 512 | 373 | 351 | 374 | 379 |

| Scene | Last solved | Errors | Adjacent solved | Errors | Direct solved | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| 640 | 279 | 3,221 | 259 | 4,955 | 369 | 183 |
| 768 | 344 | 1,213 | 320 | 2,898 | 380 | 61 |
| 896 | 366 | 613 | 339 | 2,311 | 383 | 21 |
| 1,024 | 371 | 446 | 344 | 2,152 | 383 | 21 |

Each method received 393,216 correctness bits on fresh walks.
The delayed methods made 99,885 live mistakes before output
practice. Direct made fewer live mistakes on every layout.
Each two-layer learner used 1,179,648 raw bit reads, 196,608
three-bit teaching packets, 196,608 sender calls, 393,216
delivered message bits and 196,608 output votes. Teaching
traffic was **589,824 bits**. C105's change-triggered protocol
on these same walks would need 196,224 one-bit indicators
and 16,538 replies of three bits, totaling 245,838.

| Method | Record reads | Writes | Rule checks | Live errors |
|---|---:|---:|---:|---:|
| Last | 196,608 | 196,608 | 124,450 | 100,799 |
| Adjacent | 196,608 | 196,608 | 124,450 | 102,305 |
| First | 196,608 | 1,536 | 704,010 | 100,844 |
| Changes | 196,608 | 196,608 | 124,450 | 102,962 |
| Known | 196,608 | 196,608 | 99,560 | 103,162 |
| LastKnown | 196,608 | 196,608 | 99,560 | 101,098 |
| Pattern | 6,144 | 196,608 | 22,215 | 100,799 |
| Direct | 393,216 | 393,216 | 0 | 3,103 |
| Late | 196,608 | 196,608 | 0 | 102,961 |

Reads and writes count logical slots, excluding evaluator
snapshots. Pattern scans 16 slots per sender at the cutoff.
First repeats comparisons against its fixed reference.
Direct reads 1,572,864 raw bits. Late reads half as many.

**Storage per layout.** Last has 16 record bits, four witness
bits, five survivor bits and two initial input bits per sender,
216 bits over eight senders. Adjacent also keeps two bits per
sender for the previous context. Pattern has 32 record and
two initial bits per sender, 272 persistent bits before scan
scratch space. It retained 6,079 observations across fresh
walks against Last's 1,536. Sharing one table per teacher
across 249 distinct teachers could reduce Pattern's state to 8,736
bits across those walks against 10,368 for Last, before
routing overhead. This sharing was not implemented.

During output practice the two-layer methods need 32 frozen
sender bits plus 32 signed margins and coverage flags. Eleven
bits per margin suffice, totaling 416 bits including coverage.
Direct and Late use 256 bits for answers and validity. Frozen
two-layer and direct networks take 64 and 128 bits respectively
and 16 and eight lookups per scene, excluding addresses. On
the fresh walks, training with logging and serving recipients
took 1.29 and 0.32 CPU seconds for Last, 1.30 and 0.18 for
Pattern, 1.13 and 0.10 for Direct. Timings are descriptive.

Replacing all messages with a donor's gave both answers right
on 58,604 of 59,101 conflicting targets for Last. Individual
sender flips missed 1,946 of 194,610 expected changes, added
408 on 198,606 closed connections and changed zero of
1,179,648 unsubscribed answers.

The result assumes reliable reports, stationary gates and
supplied inputs. **Next test, untried.** Ask a second subscriber
for evidence when the first teacher leaves a tie. Compare
against using that same communication budget on the first
teacher, including the three ambiguous cases and fresh walks.

## Reproduce

CPU, Python 3.12.3. Plan `f68e4cbe` preceded code. From here
run `make run verify OUT=/tmp/c107-new` with the pinned C105
archive. [Thirty-six tests](/home/user/data/research/column/exp_00107/tests-after.log)
passed before and after. Self-review used
[separate reconstruction](../dev/check_context_bits.py) to
[verify 864 fits](/home/user/data/research/column/exp_00107/verify.log).
Adjacent, Known, Direct and Late matched the four C105
controls on all old walks. Each layout had 512 recipients
and 512 donors disjoint from each other and practice. Across
independent layouts, 508 distinct probes occurred in practice
and 297 in other probe lists. No state crossed layouts.

A [repeat](/home/user/data/research/column/exp_00107/compare.log)
matched scores, histories and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00107/browser.log)
checked 540 summary rows, 768 sender views, 3,072 slots,
68,740 comparison rows and 6,912 method rows at each of
three widths.
[Metrics](/home/user/data/research/column/exp_00107/metrics.log) · [CPU](/home/user/data/research/column/exp_00107/001_context_bits/resources.json) · [Source hashes](/home/user/data/research/column/exp_00107/source.sha256) · [Result hashes](/home/user/data/research/column/exp_00107/results.sha256)
