# c/00105 · When does silence teach a lower rule?

**Complete · 2026-12-28** · Source `c/00105` (`901c18b6`) · [Plan](../tasks/00096-visible-changes.md) · [Runner](../dev/visible_changes.py) · [Reproduce](Makefile)

**Trust silence after a reader has shown it can respond under
the same partner inputs.** With upper gates that could hide
a sender change, this rule used **3,162 silent lessons with
zero false ones**. It learned **374/384** sender rules up to
sign. Drawing the same number of silences per sender at
random averaged 349 correct. Trusting every silence got 325.

**The grouping was supplied.** The two-layer learner solved
358 readers and made 1,050 test errors. A direct lookup on
the supplied four inputs solved **383** and made **25**
errors. Giving the learner the additional prior that lower
rules could never be XOR also removed the clear advantage of
the silence test.

[Inspect a lesson](/home/user/data/research/column/exp_00105/001_visible_changes/comparison.html) · [Scores](/home/user/data/research/column/exp_00105/001_visible_changes/summary.json) · [Histories](/home/user/data/research/column/exp_00105/001_visible_changes/evidence.json)

## What a change reveals

[C90](../00090-hidden-logic/README.md), [C101](../00101-unique-rule/README.md)
and [C103](../00103-wait-for-evidence/README.md) used upper
XOR. Whenever one sender flipped, the reader's answer flipped.
An AND reader can hide a change whenever the other message
is zero.

Take 24 walks from C101, seeds 10101–10124, and add 24 new
walks, 10501–10524. Start with 24 random bits. Flip one
uniformly chosen bit at each of the next 1,023 steps. Each
of eight neighboring pairs on a ring detects a random input
pattern, optionally inverting the result. Each of eight
shuffled readers takes two disjoint pairs two places apart.
Replace XOR with a hidden detector of a particular two-bit
message pattern, again up to sign. Shuffle all eight such
gates across the readers on each layout.

Supply the true pairs and routes. Both layers start empty.
Each reader guesses, then recovers its answer from its guess
and one correctness bit. No lower labels, signs, flip indices
or replay. During the first 512 scenes each sender detects
changes in its own inputs. On each change it asks its first
subscriber by reader index for three bits. Did that reader's answer change?
What are the other pair's two raw bits?

Only one raw bit moved. The partner stayed fixed. If the
answer changed, the sender changed and the reader must
distinguish the two sender states under these partner inputs.
**Visible** records that fact in a four-bit list, one bit per
partner pattern. At a later transition under the same pattern,
an unchanged answer proves the sender stayed still.

Try **10508, sender 4** in the viewer. At scene 65 its input
moved from 01 to 00. Reader 3 changed its answer with the
other pair at 10. At 189 the sender input moved from 01 to
11, again with partner 10. The reader stayed silent. That
ruled out lower XOR. Visible learned the right rule. All
taught 25 hidden changes as silence and Draw2 taught four.
Both chose a wrong rule and their two subscribers made 57
test errors combined. Visible made none on those readers.

## Does it matter which silences we take?

Always teach a change. **All** teaches every silence and
**Flips** skips every silence. **Offset** reads the same
four-bit list at the wrong pattern, using each of the three
nonzero XOR offsets. **Draw** matches Visible's silence count
for each sender. After the first positive lesson, count silent
transitions by the four undirected edges of the two-bit
square. At 512 sample the required number from those counts
without replacement. Use three draws per layout. **Known**
uses only positive lessons and excludes lower XOR in advance.

For each accepted lesson count disagreements for five genuine
two-input rules up to sign, four for Known. At 512 take the
minimum in [C86](../00086-shared-pairs/README.md) order and
orient the table to output zero at the first input. From
513 each reader votes on the two frozen messages. **Late**
votes on the four raw bits from 513. **Direct** starts at
scene one. Before practice, on ties and at missing entries
all readers predict zero.

Each group has 192 senders, 192 readers and 98,304 frozen
test answers from 512 unseen scenes per layout. Solved
requires all output entries visited and correct predictions
on all 16 assignments. Each mean averages three related
fits. The walk inputs and lower rules in the reused group
came from C101. All upper gates are new.

| Method | Reused right | Solved | Errors | Fresh right | Solved | Errors |
|---|---:|---:|---:|---:|---:|---:|
| Visible | 189 | 185 | 291 | 185 | 173 | 759 |
| All | 164 | 138 | 2,892 | 161 | 129 | 2,846 |
| Flips | 134 | 92 | 6,857 | 140 | 97 | 6,273 |
| Offset mean | 160 | 132.67 | 3,202.67 | 159.33 | 127.67 | 3,260.67 |
| Draw mean | 174.67 | 158.33 | 1,687.33 | 174.33 | 153.33 | 1,863 |
| Known | 185 | 178 | 651 | 185 | 174 | 775 |
| Late | — | 172 | 415 | — | 162 | 609 |
| Direct | — | 192 | 0 | — | 191 | 25 |

**The planned teaching test passed.** Visible had more
correct senders, more solved readers and fewer errors in
both groups against All, Flips, Offset and Draw. Each
comparison held after removing any single layout. Every
individual draw and offset also lost on all three measures.
Against mean Draw, Visible made fewer errors on 15 reused
and 13 fresh layouts, more on one fresh layout.

**Known was competitive.** XOR fits every positive lesson
on a one-bit walk. Flips tied on all 384 senders, leaving
selection to rule order. With XOR excluded, Known tied
Visible on fresh sender accuracy, solved one more reader
and made 16 more errors. The separate test against Known
failed. Across both groups Visible got eight right that
Known missed and lost four that Known got right.

## When the gate rarely opens

A partner pattern enables a sender if the gate responds to
that sender there. Because each lower rule has one rare
output, this happens at one or three of the four partner
patterns. Unique counts correct rules alone at zero
disagreements. False counts taught silences that hid changes.

| Method | Right of 185 with one | Unique | False | Right of 199 with three | Unique | False |
|---|---:|---:|---:|---:|---:|---:|
| Visible | 175 | 159 | 0 | 199 | 199 | 0 |
| All | 126 | 0 | 2,829 | 199 | 7 | 1,024 |
| Flips | 127 | 0 | 0 | 147 | 0 | 0 |
| Draw mean | 150 | 24.67 | 282.33 | 199 | 26.33 | 413 |
| Known | 171 | 151 | 0 | 199 | 199 | 0 |

Every Visible error in a lower rule came from a tie with
only one enabling pattern. The fixed order resolved 16 of 26
ties correctly. Eight of the ten wrong senders had
accepted no silence. All had a correct candidate remaining.

**What information was lost?** The evaluator enumerated
five rules for each pair and 16 upper tables against every
raw quartet and teacher answer through 512. With this richer
record, **382** senders had a single compatible rule, including
nine of the ten wrong choices. Five rules still fit sender 1
on 10121, and three fit sender 7 on 10520. These counts
use one teacher and the supplied grouping. Even on complete
truth tables, 102 of 384 readers admitted all three possible
partitions. The remaining 282 admitted only one.

A [retrospective check](/home/user/data/research/column/exp_00105/detail.log)
found that **six** wrong choices contradicted a silence
seen before its partner pattern became a witness. On 10105
sender 6 ignored silences at 49 and 55 under pattern 10.
The first positive lesson there came at 57. Later changes
left 0110 and 0111 tied. The learner chose 0110, sent as
1001, costing 138 test errors across readers 3 and 4.

A different failure occurred on **10510, sender 3**. Every
transition with partner 01 changed the answer. No useful
earlier silence existed. Yet at scenes 1 and 85 the same
partner accompanied inputs 01 and 11 with answer zero for
both. Scene 3 had already shown sensitivity there. Comparing
the two separated observations would rule out XOR.

## What the readers learned

Pooled checkpoints count correct lower rules through 512
and solved readers and recipient errors afterward.

| Scene | Visible right | All | Flips | Known | Draw mean |
|---:|---:|---:|---:|---:|---:|
| 64 | 194 | 228 | 170 | 190 | 187.33 |
| 128 | 260 | 263 | 209 | 257 | 251.67 |
| 256 | 331 | 296 | 245 | 318 | 311 |
| 384 | 357 | 311 | 263 | 349 | 332 |
| 512 | 374 | 325 | 274 | 370 | 349 |

| Scene | Visible solved | Errors | Late solved | Errors | Direct solved | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| 640 | 249 | 4,016 | 2 | 28,249 | 373 | 234 |
| 768 | 334 | 1,323 | 103 | 7,710 | 382 | 25 |
| 896 | 352 | 1,076 | 242 | 2,845 | 383 | 25 |
| 1,024 | 358 | 1,050 | 334 | 1,024 | 383 | 25 |

All led on sender accuracy early. Visible overtook it at
the 256 checkpoint. At 1,024 Visible solved more readers
than Late in both groups but made 150 more errors on fresh
layouts. Direct missed just one raw combination on 10502,
reader 2. It made fewer live mistakes on every layout.

Twenty Visible readers used a wrong sender and made **948**
errors despite fully visited tables. Six readers with correct
senders lacked an output entry. Three defaults were correct,
giving **361** correct functions. The other three cost **102**
errors. Visible solved every reader on 36 of 48 layouts.

Swapping the full message vector for an independent donor's
gave both answers right on 58,118 of 59,038 differing targets.
Flipping a single sender should change the reader only when
its gate is open. Of 194,406 required changes, 3,577 were
missed. There were 2,068 extra changes on 198,810 closed
connections and zero on 1,179,648 unsubscribed answers.

## Cost and next test

Each method received 393,216 correctness bits. Every two-layer
fit used 819,124 raw bit reads, 196,224 one-bit requests or idle
indicators, 16,346 three-bit replies, 196,608 sender calls,
393,216 delivered message bits and 196,608 output votes.
Of 12,171 silences, 3,853 hid a change. Visible checked one
witness bit per silence. Draw additionally kept four edge
counts and a quota per sender and sampled 3,162 times.

| Method | Silent lessons | False lessons | Rule comparisons | Live errors |
|---|---:|---:|---:|---:|
| Visible | 3,162 | 0 | 36,685 | 103,280 |
| All | 12,171 | 3,853 | 81,730 | 107,585 |
| Flips | 0 | 0 | 20,875 | 112,080 |
| Offset mean | 4,386.67 | 1,413.67 | 42,808.33 | 108,162.33 |
| Draw mean | 3,162 | 695.33 | 36,685 | 105,402.33 |
| Known | 0 | 0 | 16,700 | 103,623 |
| Late | — | — | — | 105,029 |
| Direct | — | — | — | 3,195 |

Delayed learners made 101,865 live errors during the common
zero-guess phase. Direct made 393,216 output votes and read
1,572,864 raw bits. Late used half of each. A sender keeps
five disagreement counts, two two-bit inputs and four
witness bits. Known uses four counts. Readers keep 32 output
margins per network, 128 for raw lookup, plus coverage.
Frozen networks take 64 entries and 16 calls per scene for
two layers or 128 and eight for one. Training with logging
and serving recipients took 1.00 and 0.17 CPU seconds for
Visible and 0.90 and 0.09 for Direct. Timings are descriptive.

The result depends on fixed rules, reliable answers, disjoint
supplied pairs and one-bit changes. **Next test, untried.**
Record the last input, answer and a validity bit for each
partner pattern. That would take 16 bits per sender. Compare
separated observations under the same pattern, charging for
extra state and observations.
Keep the same teaching window and the Known control.

## Reproduce

CPU, Python 3.12.3. Plan `0701c6aa` preceded code. From
this directory run `make run verify OUT=/tmp/c105-new`
with pinned C101 data. [Twenty-six tests](/home/user/data/research/column/exp_00105/tests-after.log)
passed before and after. Self-review used
[separate reconstruction](../dev/check_visible_changes.py)
to [verify all 576 fits](/home/user/data/research/column/exp_00105/verify.log).
Each layout had 512 recipients and 512 donors disjoint from
each other and practice. Across independently trained layouts,
132 distinct probes appeared in practice and 78 in other
probe lists. No state crossed layouts.

A [repeat](/home/user/data/research/column/exp_00105/compare.log)
matched scores, histories and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00105/browser.log)
checked 320 summary rows, 3,840 sender views, 163,460 lessons
and 7,680 reader outputs at each of three widths.
[Metrics](/home/user/data/research/column/exp_00105/metrics.log) · [CPU](/home/user/data/research/column/exp_00105/001_visible_changes/resources.json) · [Source hashes](/home/user/data/research/column/exp_00105/source.sha256) · [Result hashes](/home/user/data/research/column/exp_00105/results.sha256)
