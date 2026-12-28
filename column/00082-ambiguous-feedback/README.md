# c/00082 · Can two senders relearn at the same time?

**Complete · 2026-12-28** · Source `c/00082` (`77124149`) · [Plan](../tasks/00073-ambiguous-feedback.md) · [Runner](../dev/ambiguous_feedback.py) · [Reproduce](Makefile)

**Yes, with a second exchange of local reports.** Relay recovered
**192/192** changed input pairs and truth tables. It woke no
unchanged cell, accepted no wrong teaching target and made no
mistakes on 180,224 final answers from affected readers.

The extra exchange served two different purposes. For **adjacent**
senders it caught wrong teaching targets. For **opposite** senders
it prevented two unnecessary restarts. When the changes were
on separate cycles, the original [C81](../00081-reader-feedback/README.md)
rule already worked and the extra messages bought nothing.

[Inspect the first simultaneous mistakes](/home/user/data/research/column/exp_00082/001_ambiguous_feedback/comparison.html) · [Scores](/home/user/data/research/column/exp_00082/001_ambiguous_feedback/summary.json) · [Inputs and histories](/home/user/data/research/column/exp_00082/001_ambiguous_feedback/evidence.json)

## One extra exchange

Start from [C80 Ready](../00080-local-readiness/README.md) on
archived layouts 8001 and 8002 and fresh 8201 and 8202. Both
layers originally had direct feedback. All 16 leaders were
exact on every layout. Eight lower cells predict neighboring
XORs on a ring hidden among 24 fair inputs. The fixed upper
readers use pairs of lower predictions among 16 distractors.
Each forecasts the XOR of those two true lower answers.

The learned connections form two cycles of four senders. After
all predictions, each reader returns one correctness bit to each
of its two senders. Each sender then passes its **other** report
to the neighbor across that reader. This gives every sender the
four reports on its cycle. It needs only the learned connections.

Accept if all readers succeed or exactly two adjoining readers
fail. In the latter case their shared sender made a mistake.
Otherwise abstain. With at most two wrong messages on a cycle,
a pair of mistakes gives either two disjoint reader failures
or four failures. Neither can be mistaken for a single error.

## Two silent changes

Each episode starts from the original network. After 1–128
unchanged scenes, replace one random argument of each of two
lower XORs by different raw inputs outside the ring. The two
old rules use disjoint inputs. Keep all message slots. Upper
targets follow the new lower truths. No learner gets the change
time or intended roles.

- **Readers** repeats C81. Wake when both direct readers fail.
  Use that same test to infer errors during learning.
- **Relay** requires the extra agreement above before waking
  or teaching. A rejected report gives no votes or sender counts.
- **Yoked** uses Relay to wake, then Readers to teach. Accept at
  the same attempt numbers as this sender in its other Relay
  episode with that relation. This blind schedule arrives only
  at wake. It matches update counts per layout and relation.
- **Direct** uses Relay to wake and gets direct lower correctness
  on every attempt. Only this control gets lower supervision
  after C80.

Start learning the scene after waking, from the original random
four senders with empty counts. Pay for two pair checks on each
of 1,024 attempts. Revise the four inputs every 128 attempts
through 896 using C80's support rule. Freeze again. Each
episode has 1,280 live scenes and 512 fresh open probes.

## What changed

Each relation has 32 episodes with 64 changed and 192 unchanged
lower rules. Eight episodes share each initial layout. Opposite
repeats four unordered pairs per layout with fresh draws.
Solved requires the intended pair and all four votes. Wrong
updates count incorrect teaching targets across all active
cells. The remaining columns count errors
on affected upper outputs after the switch, in the last 256
scenes and on final probes. Count a shared reader only once.

| Relation | Method | Solved | False wakes | Wrong updates | Live | Late | Test |
|---|---|---:|---:|---:|---:|---:|---:|
| Adjacent | Relay | 64 | 0 | 0 | 19,748 | 0 | 0 |
| Adjacent | Readers | 34 | 0 | 11,135 | 43,936 | 6,142 | 12,348 |
| Adjacent | Yoked | 18 | 0 | 12,125 | 50,336 | 9,302 | 18,454 |
| Adjacent | Direct | 64 | 0 | 0 | 13,682 | 0 | 0 |
| Opposite | Relay | 64 | 0 | 0 | 20,286 | 0 | 0 |
| Opposite | Readers | 0 | 64 | 65,154 | 76,726 | 16,262 | 32,742 |
| Opposite | Yoked | 64 | 0 | 0 | 21,220 | 0 | 0 |
| Opposite | Direct | 64 | 0 | 0 | 17,896 | 0 | 0 |
| Across | All four each | 64 | 0 | 0 | 19,186 | 0 | 0 |

Adjacent has 115,989 live, 24,576 late and 49,152 test answers.
Opposite and Across have 154,320 and 154,876 live respectively,
then 32,768 late and 65,536 test each. No other upper readers
erred. The [planned recovery criteria](../tasks/00073-ambiguous-feedback.md)
passed on each group. Across matched through every update.
Relay made 59,220 live mistakes versus 50,764 for Direct.

### Adjacent errors hide the need for correction

The shared reader gets two wrong inputs and answers correctly.
Each wrong sender sees just one failing reader. Readers therefore
treats both wrong guesses as correct. Relay withheld 4,517 active
reports here. **Every one would have taught the wrong answer.**
Yoked withheld the same number but recovered only 8/32 archived
and 10/32 fresh rules. This passed the selection criterion on
both groups. Relay beat Readers on live errors in 29/32 episodes
and Yoked in 30/32.

### Opposite errors implicate innocent senders

On **8001, L1 and L5**, the switch was at scene 38. Both erred
at 40 and all four readers failed. Readers woke L3 and L7 too.
Across all 32 episodes it lost every one of the 64 unaffected
rules on those cycles, making 16,357 lower test errors there.
It reinforced 48,926 wrong guesses and flipped 16,228 correct
ones during training.

Relay and Yoked kept the two unaffected senders frozen.
Each changed sender then had reliable neighbors. Both of its
readers failed exactly when it erred. **All 3,810 reports Relay
withheld during active learning would have been correct.**
Yoked tied on recovery and won 16/32 live comparisons. On fresh
layouts it made 10,390 live errors versus 11,352 for Relay.
Selective withholding after wake earned no credit here.

## Selection and cost

On both same-cycle tasks Relay accepted every correct guess.
It accepted just 7,517/12,034 wrong guesses on Adjacent and
6,223/10,033 on Opposite. The median wake was on the third
changed scene for both. Different predictions can alter later
wakes. Relay and Yoked woke on identical dates for 61/64 and
56/64 changed cells respectively. As a further check, applying
the blind schedule to **saved Relay guesses** would admit 3,665
wrong teaching targets for Adjacent and none for Opposite.
This comparison holds histories fixed. [Details](/home/user/data/research/column/exp_00082/mechanism.log)

| Method | Training checks | Frozen reads | Updates | Rankings | Peak pairs | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| Relay | 393,216 | 1,769,472 | 188,281 | 1,344 | 12 | 16.00 |
| Readers | 524,288 | 1,703,936 | 262,144 | 1,792 | 24 | 19.81 |
| Yoked | 393,216 | 1,769,472 | 188,281 | 1,344 | 12 | 15.52 |
| Direct | 393,216 | 1,769,472 | 196,608 | 1,344 | 12 | 16.96 |

Totals over 96 episodes per method. Peak counts active histories.
Each update measures all 24 senders. Each method received
983,040 upper reports and made 1,966,080 return deliveries.
Relay, Yoked and Direct sent another 1,966,080 one-bit reports
between neighbors, each via one shared reader. Direct also
used 196,608 lower labels. Yoked needed 196,608 schedule bits
from Relay. CPU includes logging. Tests and the 183,936 reads
for the four shared C80 starts are separate.
[Totals](/home/user/data/research/column/exp_00082/metrics.log) · [Timings](/home/user/data/research/column/exp_00082/001_ambiguous_feedback/resources.json)

Use the extra exchange when two mistakes can occur together on
one four-cell cycle. The topology, reliable readers and error
limit matter. Three mistakes can mimic one, as C81 showed.
This result does not establish recovery under noisy feedback.

## Reproduce

CPU, Python 3.12.3. Plan `34cb035a` preceded implementation.
Run `make run verify OUT=/tmp/c82-new` here with pinned C80 and
C81. [68 tests](/home/user/data/research/column/exp_00082/tests-after.log)
passed. Self-review with [separate reconstruction](../dev/check_ambiguous_feedback.py)
[verified](/home/user/data/research/column/exp_00082/verify.log)
all starts, donor schedules, 1,703,936 training pair checks,
7,012,352 frozen reads, 835,314 updates and 3,145,728 probe
forecasts. A [full repeat](/home/user/data/research/column/exp_00082/compare.log)
matched inputs, histories, scores and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00082/browser.log)
checked 384 views at each of three widths.
