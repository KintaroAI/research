# c/00112 · How much raw history must survive a delayed request?

**Complete · 2026-12-28** · Source `c/00112` (`17897427`) · [Plan](../tasks/00103-recent-history.md) · [Runner](../dev/recent_history.py) · [Reproduce](Makefile)

**With the same questions as [C111](../00111-request-input/README.md),
both buffers needed 30 observations** to recover 90% of
the benefit of full replay. The reader could use a shorter
record when it chose questions to resolve its own remaining
doubts. Keeping the first 21 observations or the most recent
22 then sufficed.

Keeping the first 30 and choosing new questions preserved
all 224 exact solutions and matched all 228 held error
counts. It cost 17 more wrong guesses during practice.
**Neither storage rule won** under the registered requirement
of a lower threshold with both fixed and adaptive questions.

[Explore every capacity](/home/user/data/research/column/exp_00112/001_recent_history/comparison.html) · [Predictions and scores](/home/user/data/research/column/exp_00112/001_recent_history/summary.json) · [Paid histories](/home/user/data/research/column/exp_00112/001_recent_history/evidence.json)

## Keep the requests fixed

Reuse all 192 previously studied C111 layouts. Each task
asks a new reader to combine two hidden detectors using
a nonlinear gate. Stay tries all 224 pair and gate choices
on eight frozen messages. After 32 reports and again
after each of four extra questions, switch to raw inputs
if every candidate has made a mistake. Replay retained
observations into 3,584 rules that also try four exceptional
patterns for each raw pair. Break ties in C111 order.
Each new guess earns one correctness bit, enough to recover
the answer. This assumes supplied raw groupings and clean
feedback. The learner never sees the target identities.

Requests occurred after 32 reports on 220 tasks, after 34
on four and after 35 on four. Refit only these 228 requests.
The 18,204 unchanged outcomes include 28 tasks the frozen
signals could never solve but whose practice stayed consistent.
The old detector and reader tables stay frozen.

Try every capacity from zero through 36. **Recent** overwrites
the oldest observation. **First** stops writing once full.
After switching, update from new answers as they arrive.

- **Fixed** uses C111's full replay questions, one offer
  index per round. The choices may convey information
  about discarded observations.
- **Empty** fixes questions to those of a teacher that
  started with no history. Both teachers learn from
  subsequent answers. Neither supplies predictions or reports.
- **Adaptive** needs no teacher. Ask the question that
  divides the reader's current best rules most evenly,
  using the same 32 offers, tie orders and report budget.

## Minimum capacity in observations

Require 90% of C111 full replay's improvement over Stay
on **both** exact functions and held errors in each group.
A threshold must pass at every larger capacity too.
For example, Adaptive First solved 68 earlier tasks at
21 records, then dropped to 66 at 22.
Strict preserves every full solution with no more held
errors per group. The final column repeats the combined
90% test after omitting each affected layout in turn.

| Questions and buffer | Earlier | Later | C111 fresh | Combined | Strict | Omit one |
|---|---:|---:|---:|---:|---:|---:|
| Fixed · recent | 30 | 26 | 27 | 30 | 34 | 27–31 |
| Fixed · first | 30 | 28 | 30 | 30 | 35 | 30 |
| Empty · recent | None | None | 29 | None | None | None |
| Empty · first | None | None | 31 | None | None | None |
| Adaptive · recent | 20 | 22 | 21 | 22 | 31 | 21–24 |
| Adaptive · first | 19 | 21 | 18 | 21 | 30 | 19–23 |

**Only ten layouts triggered requests**, four earlier,
three later and three in C111's fresh group. Eight gates
share each stream. The one-record adaptive lead reversed
when omitting layout 10121, with First needing 23 and
Recent 22. Even full replay with the empty teacher
solved only 61 of the earlier group's 72 full solutions
and 61 of 68 later.

## Outcomes on the 228 requests

Exact requires all 256 answers right. Held errors cover
43,776 answers outside practice and the offer. Only 192
of those use a relevant four-bit pattern absent from both,
none in C111's fresh group. Live errors count guesses
before each of 36 reports. Lost and extra count exact
solutions relative to C111 full. Stay solved none, so
each exact solution is a gain against Stay. C111 empty
chooses its own questions with zero retained records.

| Reader | Exact | Held errors | Unseen errors | Live errors | Lost | Extra |
|---|---:|---:|---:|---:|---:|---:|
| Stay | 0 | 7,046 | 80 | 1,900 | 224 | 0 |
| C111 full | 224 | 76 | 0 | 1,732 | 0 | 0 |
| C111 empty | 1 | 13,181 | 78 | 2,120 | 223 | 0 |
| Fixed · recent 30 | 215 | 334 | 0 | 1,732 | 9 | 0 |
| Fixed · first 30 | 213 | 267 | 0 | 1,738 | 11 | 0 |
| Fixed · first 21 | 159 | 1,428 | 66 | 1,753 | 65 | 0 |
| Empty · first 36 | 204 | 432 | 16 | 1,709 | 20 | 0 |
| Adaptive · recent 22 | 210 | 322 | 0 | 1,830 | 14 | 0 |
| Adaptive · first 21 | 207 | 396 | 24 | 1,827 | 17 | 0 |
| Adaptive · first 30 | 224 | 76 | 0 | 1,749 | 0 | 0 |

**Same first 21 records, different questions.** Adaptive
changed the sequence on 114 requests. It gained a net
48 exact solutions at the cost of 74 extra live errors.
On 10121, pair 1 and 4, gate 0010, the fixed questions
drew four correct guesses yet left three rules tied and
22 held errors.
Adaptive missed its first two guesses and ended with a
single exact rule.

**Timing matters.** On 10707, pair 3 and 7, gate 1000,
one question remained. With the first 21 records, fixed
offer 26 left three rules tied and chose an exact one.
Adaptive offer 13 left four tied and 20 held errors.
Adaptive First at 21 solved six of eight late requests.
Across all requests it improved on Stay's held errors
219 times, tied five times and regressed four times.

## Memory and work

This is explicit memory of experience. Each paid record
costs 16 bits for the eight raw pair patterns and
one answer bit at the reader, with order implicit. Capacity
drops from 612 bits per task to 357 for First at 21,
374 for Recent at 22 or 510 for First at 30. Charge writes
even when no request arrives. First at 21 wrote 6,580,224
bits across all tasks. Any nonempty Recent buffer still
wrote 11,265,220. These costs exclude counters, masks
and addresses.

Adaptive First at 21 replayed 4,788 records, sending
76,608 historical raw bits against 117,056 for full
replay. Opening remaining offers cost another 116,416
raw bits either way. The 892 post-switch questions scanned
102,301,696 candidate entries. Total candidate predictions,
updates and scans fell only from 1,117,205,376 to
1,099,084,672 across all tasks. All policies received
663,552 correctness reports.

Each fixed schedule uses 892 choices of five bits each.
Generating them online would require the teacher's own
counters and scans. With shared offer predictions, the full
teacher needs 157,939,712 operations including full
history replay. The empty teacher needs 105,498,624.
These replace the student's post-switch scans. Only
Adaptive demonstrates independent use of a reduced buffer.

## Reproduce

Plan `7ea0c732` preceded code. CPU, Python 3.12.3, NumPy
2.4.2. From this directory with C111's pinned archive,
run `make run verify OUT=/tmp/c112-new`.
[All 74 experiment tests](/home/user/data/research/column/exp_00112/tests-after.log)
passed before and after. The shared smoke target at
this revision skipped its assertions as recorded in
[C109](../00109-recombine-detectors/README.md).

Self-review by [separate reconstruction](../dev/check_recent_history.py)
[verified all 50,616 fits](/home/user/data/research/column/exp_00112/verify.log)
including trigger times, retained rows, questions, feedback,
scores, thresholds and costs. A [repeat](/home/user/data/research/column/exp_00112/compare.log)
matched scores, histories and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00112/browser.log)
checked every task and all aggregate controls at three widths.

[Metrics and cases](/home/user/data/research/column/exp_00112/metrics.log) · [CPU](/home/user/data/research/column/exp_00112/001_recent_history/resources.json) · [Source hashes](/home/user/data/research/column/exp_00112/source.sha256) · [Result hashes](/home/user/data/research/column/exp_00112/results.sha256)
