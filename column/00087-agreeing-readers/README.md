# c/00087 · Should a cell skip a lesson when only one reader changes?

**Complete · 2026-12-28** · Source `c/00087` (`12f8ad32`) · [Plan](../tasks/00078-agreeing-readers.md) · [Runner](../dev/agreeing_readers.py) · [Reproduce](Makefile)

**Yes, when several inputs change together.** With four flips
per step, accepting a lesson only when the two readers agreed
recovered **47 of 48** lower rules. Using every report recovered
18. Withholding the same number at random recovered four.
Upper mistakes on fresh inputs fell from 9,754 to 502 out of
24,576, with none on either new layout.

At two flips, agreement recovered all 48 rules. At one flip all
methods finished perfectly. The old readiness test failed to
recognize successful learning on both noisy walks.

[Inspect lessons and leaders](/home/user/data/research/column/exp_00087/001_agreeing_readers/comparison.html) · [Scores](/home/user/data/research/column/exp_00087/001_agreeing_readers/summary.json) · [Histories](/home/user/data/research/column/exp_00087/001_agreeing_readers/evidence.json)

## What the cell can tell

[C85](../00085-transition-votes/README.md) trained eight empty
lower cells from upper correctness alone. Retain the
[C80](../00080-local-readiness/README.md) upper XOR readers
and message positions. Each lower cell has to find two hidden
inputs among 24 and learn XOR or XNOR with a random sign. After
both layers predict, each reader uses its guess and correctness
to recover the true upper answer. After the first reports,
agree on signs in two rounds over the learned edges. A reader
then sends each endpoint just whether its answer changed.

- **All** takes both readers changing as a vote for change and
  everything else as a vote for no change. It reproduced C85
  Transitions on all four original layouts.
- **Agree** skips the lesson when exactly one reader changes.
- **Shuffled** skips the same number of lessons per cell per
  128 scenes, choosing the times randomly. This diagnostic
  needs a completed Agree run for block counts. It could
  not choose those times online.

Check the leader and a least-observed challenger among six
pairs every scene. Each pair counts mistakes for all five
two-input Boolean functions up to complement. Use the previous
and current pattern to predict a change. Orient each fit to
zero on that pair's pattern at scene one. A skipped lesson
adds no observation or vote. The previous input still advances.
All methods count input flips coinciding with both readers
changing, even on skipped steps. Revise the four senders every
128 scenes through 896 and protect consistent leaders from 256.

## Does withholding improve prediction?

Replay 8401–8404. Draw two new layouts, starting connections,
signs, walks and probes with seeds 8701–8702 on the inherited
8001–8002 readers. Flip one, two or four uniformly chosen
distinct raw bits after each scene. Give no lower feedback.

| Flips | Method | Live errors | Last 256 | Test errors | Lower rules | Paths | Joint swaps |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | All | 6,808 | 0 | 0 | 48 | 48 | 12,258 |
| 1 | Agree | 6,814 | 0 | 0 | 48 | 48 | 12,258 |
| 1 | Shuffled | 7,456 | 0 | 0 | 48 | 48 | 12,258 |
| 2 | All | 16,016 | 3,410 | 3,038 | 41 | 35 | 9,961 |
| 2 | Agree | 6,514 | 384 | 0 | 48 | 48 | 12,258 |
| 2 | Shuffled | 19,722 | 4,630 | 6,430 | 34 | 23 | 7,456 |
| 4 | All | 23,134 | 5,470 | 9,754 | 18 | 9 | 4,832 |
| 4 | Agree | 12,166 | 1,618 | 502 | 47 | 46 | 11,857 |
| 4 | Shuffled | 24,606 | 6,164 | 11,958 | 4 | 0 | 2,982 |

The first three counts are actual upper errors in 49,152 live,
12,288 late and 24,576 frozen answers. Test on 512 fresh fair
scenes per layout outside the three walks and the inherited
history. Either common sign per learned cycle is valid for lower
scoring. An intact path requires two exact, compatible rules.
Joint swaps require both answers right on 12,258 disagreements
with 512 donors per layout. Distractor swaps changed no outputs.

Agree beat both controls live on **every** two- and four-flip
layout. It passed the [planned frozen comparison](../tasks/00078-agreeing-readers.md)
at four flips. At two flips All also made zero frozen errors
on 8402 and 8701. The tie on one of two new layouts prevents
claiming a frozen advantage over All under the strict rule.
The comparison against Shuffled passed.

On just the new layouts, frozen errors at two flips went from
772 for All and 1,756 for Shuffled to zero for Agree. At four
flips they went from 3,620 and 3,838 to zero in 8,192 answers.
Agree passed both the absolute transfer and late limits on
six of six two-flip layouts and five of six four-flip layouts.

## Why it helps

The lower cell and its two neighbors in the learned cycle
use three disjoint input pairs. Each reader reports whether
the cell and one neighbor changed differently. The two readers
therefore agree whenever the neighbors changed alike. Their
shared answer is wrong only if **both neighbors changed**.

At two flips that error consumes both raw flips. The intended
pair's pattern stays fixed, so every candidate function for
that pair predicts no change. The error raises every candidate's
cost equally. It can block readiness without changing which
function fits best.

| Flips | Lessons kept by Agree | Wrong among kept | Paid updates with changed intended pattern | Wrong among those |
|---:|---:|---:|---:|---:|
| 1 | 40,832 | 0 | 3,326 | 0 |
| 2 | 35,076 | 748 | 5,309 | 0 |
| 4 | 27,972 | 3,642 | 6,052 | 451 |

The first column of counts covers 49,104 transitions, excluding
scene one. The last two count only lessons used on the intended
pair. At four flips All saw 1,950 errors on 4,647 such updates.
Enumerating all 10,626 four-bit changes predicts 1,380 wrong out
of 3,311 changed patterns before filtering and 148 out of 2,007
after. With one flip Agree withheld 8,272 correct lessons, all
with unchanged intended patterns.
[Counts by layout](/home/user/data/research/column/exp_00087/metrics.log) · [Paid checks](/home/user/data/research/column/exp_00087/detail.log)

## What still fails

Every intended pair was available after 256 scenes. On the
four-flip histories collected by All, refitting **only** the
table on each retained intended pair's paid checks produced
20 correct fits with All, 48 with Agree and 17 with Shuffled.
On Agree's own histories these counts were 40, 48 and 33.
Selection and experience also changed. Agree checked intended
pairs 32,084 times against 14,812 for All.

The [one missed rule](/home/user/data/research/column/exp_00087/case.log)
was 8402, L8. Inputs 4 and 11 had the correct votes with
12 contradictions in 89 updates. Inputs 11 and 14 had 89 in
373. Both lost priority for excessive errors and poor recent
balance. Both tables were complete. Experience broke the tie
for the wrong pair. Its 251 lower errors caused 502 upper errors.
That layout also exceeded the 20% late error limit.

C85's readiness test requires full coverage, at least 32 checks
used for teaching, complete votes and zero contradictions.
Agree reached readiness on nine cells at scene 256 with two
flips. By 384 none still qualified. At four flips none ever
qualified. At one flip three readiness declarations were false
at 256, then all 48 were right by 512. Training continued
through 1,024 regardless. **Do not use perfect consistency
as a stopping rule here.**

## Costs and limits

Per method at each flip count, 98,304 paid pair checks, 49,152
upper forecasts and correctness bits, 98,304 returns to lower
cells, 192 six-bit sign packets and 96 closure bits. Also
1,179,648 ranking observations, 336 sorts, 288 support and
384 readiness checks. The four inherited networks cost 65,536
earlier labels and 183,296 pair evaluations in total.

Agree and Shuffled actually updated 81,760, 70,248 and 56,040
pairs at one, two and four flips, including scene one. All
updated 98,304 each time. Each update reads one previous
pattern and scores five functions. Peak storage was 48 pair
histories per layout, including five counts each, plus ranking,
first and previous inputs. Shuffled additionally stores an
8,192-bit logical schedule and needs Agree's practice counts.
The learning and signaling objects occupied about 35–40 kB in
Python at block boundaries and 94–98 kB with the shuffled
schedule, excluding logs and probes. Across the three counts,
training and logging took 3.47 CPU seconds for All, 3.02 for
Agree and 3.91 for Shuffled, plus 0.10 to shuffle.
[Resource measurements](/home/user/data/research/column/exp_00087/001_agreeing_readers/resources.json)

The result assumes an inherited graph of reliable XOR readers,
immediate upper feedback and walks with few simultaneous changes.
Two fresh lower layouts still reuse earlier upper networks.
No test here starts both layers from scratch.

## Reproduce

CPU, Python 3.12.3, open probes. Plan `2a3f5947` preceded
implementation `946fc811`. The final revision changed two viewer
labels. Histories and scores matched across revisions. Run
`make run verify OUT=/tmp/c87-new` with pinned C80 and C85.
[Source hashes](/home/user/data/research/column/exp_00087/source.sha256) · [Results](/home/user/data/research/column/exp_00087/results.sha256)

[86 dedicated tests](/home/user/data/research/column/exp_00087/tests-after.log)
passed. Self-review with [separate reconstruction](../dev/check_agreeing_readers.py)
[verified](/home/user/data/research/column/exp_00087/verify.log)
884,736 checks, 711,008 updates, 442,368 reports, masks, signs,
refits, 1,105,920 probe forecasts and all decisions. A [repeat](/home/user/data/research/column/exp_00087/compare.log)
matched histories, summary and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00087/browser.log)
checked 432 views at each of three widths.
