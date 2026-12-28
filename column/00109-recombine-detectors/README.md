# c/00109 · Can a new reader find two useful frozen detectors?

**Complete · 2026-12-28** · Source `c/00109` (`9ad72292`) · [Plan](../tasks/00100-recombine-detectors.md) · [Runner](../dev/recombine_detectors.py) · [Reproduce](Makefile)

**Yes, with a short practice budget.** After 32 correctness
reports, searching eight familiar signals gave **7,956 exact
functions in 9,216 new tasks**. Learning the detectors again
from raw pairs gave 6,760. Direct lookup with the four relevant
raw inputs supplied gave 5,978. Reassigning the frozen tables
to other wires at the same cost gave only 424.

The advantage has limits. A reader told which two messages
to use solved 9,048. A reader told which four raw inputs
to search solved 8,665. By 64 reports, learning from raw
pairs also overtook reuse. **Seven wrong frozen detectors
made 168 new tasks impossible** for the two-message reader.

[Inspect any task](/home/user/data/research/column/exp_00109/001_recombine_detectors/comparison.html) · [Scores](/home/user/data/research/column/exp_00109/001_recombine_detectors/summary.json) · [Practice histories](/home/user/data/research/column/exp_00109/001_recombine_detectors/evidence.json)

## What changed

Freeze [C107 Last](../00107-context-bits/README.md) including
all mistakes. Its eight senders each read two neighboring bits
of a ring and try to detect one pattern, up to sign. An old
reader combined two disjoint senders two places apart. Use
all 12 disjoint sender pairs absent from the old routes on
each layout. Each uses a new quartet of relevant inputs.

For each pair, use every gate with one exceptional input
combination and either output polarity. Apply it to the
**true** detector bits so that wrong frozen tables have
consequences. This gives eight new tasks on a shared stream.
The earlier group uses C107's 48 walks from C105. The later
group uses C107's 48 additional walks. Both groups reuse old
layouts. Transfer concerns new combinations within a layout.

Randomly order all 256 assignments to the eight ring bits
once per layout and pair. Add 16 random irrelevant bits and
reject any full vector previously used on this layout, including
old practice and probes. Each new task starts empty at a known
boundary. Predict before each report. The guess and correctness
bit determine the binary answer. No lower labels, prior
examples or other tasks' feedback enter the new learner.

**Search** gets eight bits in a fixed random wire order for
this stream. It knows neither the intended pair nor the raw
addresses. For every pair and gate, count mistakes so far.
Use the single best candidate, breaking ties by a fixed random
order. The eight gate trials share inputs and tie order but
keep separate learner state. Score the following controls on
the same rows.

- **Shuffled** moves every frozen table to another input
  pair, preserving wire order and priorities. Accidental matches
  remained on 193 of 768 senders up to sign. This left
  only 496 tasks with any exact candidate.
- **Told** receives the intended frozen pair and searches
  its eight gates in Search's relative order.
- **Scratch** receives the eight two-bit raw pairs in the
  same wire order. For each candidate pair it also searches
  four exceptional patterns per detector. Gate choice absorbs
  sign changes.
- **Quartet** gets the four relevant raw bits in random
  order. It searches three partitions, four patterns per
  detector and eight gates. Both raw searches keep duplicate
  functions.
- **Direct** gets that same quartet and memorizes the
  observed answers. On a miss it uses the observed majority,
  with zero on a tie, as in [C88](../00088-transfer-pairs/README.md).

## The registered test at 32 reports

Each group has 4,608 tasks and 1,032,192 held answers.
Freeze after practice. Exact requires all 256 assignments
correct, allowing any grouping. Held errors count the 224
remaining assignments per task. Unseen errors count only
held rows whose four target raw bits never occurred together
in this task's practice. There were 131,328 such rows in the
earlier group and 126,720 in the later group.

| Reader | Earlier exact | Held errors | Unseen errors | Later exact | Held errors | Unseen errors |
|---|---:|---:|---:|---:|---:|---:|
| Search | 3,998 | 13,734 | 5,572 | 3,958 | 14,584 | 5,871 |
| Shuffled | 251 | 195,286 | 34,127 | 173 | 200,236 | 32,641 |
| Told | 4,512 | 3,704 | 672 | 4,536 | 2,904 | 704 |
| Scratch | 3,373 | 27,136 | 10,033 | 3,387 | 27,510 | 10,190 |
| Quartet | 4,331 | 8,928 | 8,928 | 4,334 | 8,768 | 8,768 |
| Direct | 2,927 | 34,176 | 34,176 | 3,051 | 32,192 | 32,192 |

Search needed more exact functions **and** fewer held errors
in each group. It passed against Shuffled, Scratch and Direct.
Every lead survived dropping any single layout. Reversing
all search priorities left those decisions unchanged.
Told and Quartet beat Search on both measures in both groups.

| Rival | Earlier exact wins / losses | Earlier error wins / losses | Later exact wins / losses | Later error wins / losses |
|---|---:|---:|---:|---:|
| Shuffled | 48 / 0 | 48 / 0 | 48 / 0 | 48 / 0 |
| Told | 0 / 46 | 2 / 45 | 0 / 48 | 2 / 46 |
| Scratch | 44 / 4 | 44 / 4 | 45 / 3 | 45 / 3 |
| Quartet | 9 / 37 | 18 / 30 | 4 / 42 | 14 / 33 |
| Direct | 47 / 1 | 45 / 3 | 46 / 2 | 45 / 3 |

Counts show layouts favoring Search or its rival. The rest
tied. Tasks share layouts and input streams, so they do not
give 9,216 independent replications.

**Knowing which raw bits matter changes the result.**
On the strict unseen subset Search missed 11,443 of 258,048
answers against Quartet's 17,696 and Direct's 66,368. On
the other 1,806,336 held rows Quartet and Direct were perfect.
Search missed 16,875 because a different pair can agree in
practice and fail when other inputs vary. Even when all
16 target patterns appeared in practice, Search failed on
80 of 1,048 tasks.

## Where the advantage ends

Both groups combined. Each cell gives exact tasks and held
errors. Only 32 reports determined the main verdict.

| Reader | 8 reports | 16 reports | 32 reports | 64 reports |
|---|---:|---:|---:|---:|
| Search | 2,297 / 320,284 | 5,401 / 114,274 | 7,956 / 28,318 | 8,971 / 5,882 |
| Shuffled | 135 / 614,532 | 298 / 495,296 | 424 / 395,522 | 492 / 298,558 |
| Told | 8,180 / 66,292 | 8,992 / 11,224 | 9,048 / 6,608 | 9,048 / 5,476 |
| Scratch | 506 / 511,752 | 3,219 / 208,210 | 6,760 / 54,646 | 9,002 / 3,804 |
| Quartet | 2,012 / 366,400 | 5,703 / 125,792 | 8,665 / 17,696 | 9,215 / 32 |
| Direct | 1,107 / 358,000 | 2,701 / 203,392 | 5,978 / 66,368 | 8,872 / 5,568 |

Search also beat Scratch and Direct on both measures in
each group at eight and 16 reports. At 64, Scratch won both
measures in both groups. Direct had fewer errors on later
layouts and more on earlier ones. Search still had fewer
unseen errors overall, 618 against Scratch's 804 and Direct's
5,568, on just 20,608 unseen rows.

**The frequency of the gate's exceptional input mattered.**
When it occurred on only one raw pattern in 16, Direct's
majority default worked well. At 32 it solved 2,054 of 2,304
against Search's 1,770 and made 4,000 held errors against
10,950. When it occurred on three patterns, Search solved
3,931 of 4,608 against Direct's 3,222. On nine patterns,
Search solved 2,255 of 2,304 against Direct's 702. Scratch
then solved 2,287.

## What was learned

At 32 Search picked the intended pair 7,977 times. All
7,956 exact solutions used that pair. Quartet found 1,397
exact solutions with a different partition. All were tasks
triggering on just one raw pattern. That pattern can be
detected by splitting the four bits any way.

- **Ambiguous pair.** With both detectors correct up to
  sign, Search had 1,092 failures. Every one chose another
  pair tied at zero mistakes. Another 702 exact solutions
  also had ties. Reversing priorities lost those 702 and
  recovered 742, giving 7,996 exact overall. By 64 reports,
  only 77 failures remained on intact pairs.
- **Missing signal.** Exhaustive scoring found no exact
  candidate on any of the 168 tasks touching a wrong detector.
  At 32 the best fit already contradicted practice on 136
  of them. At 64 this rose to 164. These tasks accounted
  for 4,566 of Search's 5,882 held errors at 64. Scratch
  solved 162 of them by then.

[Inspect two cases](/home/user/data/research/column/exp_00109/detail.log)
at 32 reports, with indices starting at zero.

1. **10710, pair 2 and 6, gate 1011.** In the raw order
   22, 11, 3, 16 only 1110 had shown a zero. Direct missed
   the absent patterns 1000 and 1010, costing 32 errors.
   Search found a unique fit on slots 3 and 4 and predicted
   both correctly. Scratch had three tied candidates and
   Quartet had five. Each also missed 32 answers.
2. **10702, pair 1 and 5, gate 1000.** Practice covered
   all 16 quartet patterns. Search had three perfect fits
   on the practice rows, chose the wrong pair and missed
   16 held answers. Direct and Quartet were exact. At 64
   Search recovered the pair.

**Intervention and retention.** Flip one sender bit at a
time and compare whether the prediction changes with whether
the true gate changes under the corresponding intervention.
Each checkpoint has 18,874,368 tests per message method,
with 2,359,296 expected changes. Outside counts extra changes
on senders outside the intended pair.

| Reader | 32 missed | Extra | Outside | 64 missed | Extra | Outside |
|---|---:|---:|---:|---:|---:|---:|
| Search | 148,064 | 142,496 | 94,976 | 34,480 | 28,656 | 20,480 |
| Shuffled | 1,783,488 | 1,525,824 | 1,283,904 | 1,771,856 | 1,450,320 | 1,233,792 |
| Told | 19,712 | 12,288 | 0 | 18,688 | 12,032 | 0 |

Every exact Search solution passed every flip. Before and
after transfer the frozen tables and old forecasts matched
byte for byte. Of 768 senders, 761 were right up to sign.
Of 768 old reader functions, 748 were exact. The original
393,216 recipient answers still had 1,023 errors.

## Cost

All methods received 294,912 reports through 32 steps and
589,824 through 64. Live errors count actual guesses before
each report. Checks count candidate mistakes evaluated per
task per row. State counts seven bits per cumulative mistake
counter and a fixed-width index per priority entry. Direct
uses 16 validity bits, 16 answers and a seven-bit tally.
These logical sizes exclude the public clock, shared code,
address lists, evaluator logs and temporary arrays.

| Reader | Live at 8 | Live at 32 | Live at 64 | Checks | State bits | Fit CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| Search | 21,301 | 32,456 | 34,369 | 224 | 3,360 | 2.52 |
| Shuffled | 26,162 | 74,677 | 126,954 | 224 | 3,360 | 2.50 |
| Told | 13,061 | 14,651 | 15,577 | 8 | 80 | 1.81 |
| Scratch | 25,322 | 44,801 | 47,828 | 3,584 | 68,096 | 3.40 |
| Quartet | 23,075 | 34,851 | 35,443 | 384 | 6,144 | 2.25 |
| Direct | 19,494 | 37,380 | 41,173 | 0 | 39 | 1.91 |

Search made more live errors than Direct through eight.
Its cumulative errors fell below Direct's by 16. At 32 it
charged 66,060,288 candidate checks against Scratch's
1,056,964,608. A minimum scan also visits each counter
before every prediction. Direct uses one table access and
a majority fallback. CPU seconds sum training with logging
and snapshots through 64. NumPy batches eight tasks per
stream and shares candidate predictions and priorities.
Input construction and scoring are separate. Timings are
descriptive.

Search and Shuffled need eight detector calls and eight
message bits per training row. Told needs two. Scratch reads
16 raw bits in overlapping pairs. Direct and Quartet read
four. At deployment a chosen message route needs just two
detectors and one gate, with a five-bit pair index and
three-bit gate. Raw searches need two extra two-bit detector
patterns and can also use three lookups. Quartet needs only
two bits to select the partition. Direct needs one lookup
in 16 stored answers. The prior network
cost 786,432 old reports across 96 layouts and retains
64 table bits per layout, half for detectors.

This result assumes clean feedback, fixed wires within a
task and the correct gate family. C107 supplied the original
input grouping. The comparison measures the benefit after
that investment. Only Shuffled matched Search on both training
work and the number of incoming bits. **Next test, untried.** Compare buying
one more report on a disputed prediction with requesting
a new signal after all candidates contradict practice.

## Reproduce

CPU, Python 3.12.3, NumPy 2.4.2. [Plan](../tasks/00100-recombine-detectors.md)
`62458600` preceded code. With the pinned C107 archive, run
`make run verify OUT=/tmp/c109-new` from this directory.
[Separate reconstruction](../dev/check_recombine_detectors.py)
[verified all 55,296 fits](/home/user/data/research/column/exp_00109/verify.log).
[Repeat](/home/user/data/research/column/exp_00109/compare.log)
matched scores, histories and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00109/browser.log)
checked 48 panels at each of three widths and reconstructed
one checkpoint for every fit.

Across unrelated layouts 3,195 distinct full vectors also
appeared in C107 and 2,572 repeated across new streams.
No state crossed layouts. Of 18,432 layout, pair and pattern
combinations, 18,425 had occurred in old raw practice.
Unseen refers specifically to new task practice.

[All 46 experiment tests](/home/user/data/research/column/exp_00109/tests-after.log)
passed before and after. The separate shared
`column/dev` smoke target returned success but shell parsing
skipped its assertions. A [diagnostic with line breaks restored](/home/user/data/research/column/exp_00109/smoke-diagnostic.log)
found two failures in 62 assertions at Torch seed 109,
output path numbering and streaming cell separation.
C109 uses neither helper.

[Metrics](/home/user/data/research/column/exp_00109/metrics.log) · [CPU](/home/user/data/research/column/exp_00109/001_recombine_detectors/resources.json) · [Source hashes](/home/user/data/research/column/exp_00109/source.sha256) · [Result hashes](/home/user/data/research/column/exp_00109/results.sha256)
