# Task 00155: A Slowed Life Run Twice, and Run for as Much World Time (experiment vm-00142)

**Date:** 2026-12-01
**Status:** Complete (2026-12-01), pending tag `exp/vm-00142` (the owner's word of 2026-12-01: "yes lets do #1 and #2"; #2 was this step, proposed at the end of vm-00141; the report: `../00142-slow-longer-life/README.md`)

## Context

vm-00141 (task 00154) slowed the disc world 4 and 16 times and judged the dream at equal distance travelled. Both models' dreams break. Two things it could not say, both named in its limits:

1. **There is no yardstick for a slowed world.** Every slowed life was run once. The differences between the three windows slowed 4 times (the poison held for 6 ticks with the window of 32 against 4 with the window of 8; at dreamed tick 8 in .377 of the dreams against .227) were read against what two runs of a life differ by in the world *not* slowed, on lives whose pace was still changing by .005 to .021 every 1,000 ticks.
2. **Where a slowed life levels off is not known.** The lives had as many ticks as the lives not slowed (60,000), so a quarter of their world time. At 60,000 ticks the CNN's food slowed 4 times goes .776 of its true way (.409 and .592 at 20,000 and 40,000) and its heading is not improving (off by .469 px a tick; not slowed .217). The control for world time was one life not slowed read at two young checkpoints.

I proposed, as the first step after vm-00141 and with no new code: a second run of the CNN slowed 4 times, and a life of as much world time as the lives not slowed (240,000 ticks). "That tells us whether a slow world just needs more ticks before we build anything." The owner: "yes lets do #1 and #2" (#1 was committing vm-00141).

## What is run

No new code. The CNN that sees (vm-00140's CS: `dream_cnn.py --tok 0 --extra 0 --sees 1`), the disc world slowed 4 times (`--set env.slow=4`), seed 1, all four lives together on the RTX 4090, as vm-00141's CNN lives ran.

| Life | Window | Ticks | What it is |
|---|---|---|---|
| YCS4 | 8 ticks | 60,000 | a second run of vm-00141's CS4 |
| YCS4L | 32 ticks (`--window 32`) | 60,000 | a second run of vm-00141's CS4L |
| CS4x | 8 ticks | 240,000 | CS4 for as much world time as CS not slowed has at 60,000 ticks |
| CS4Lx | 32 ticks | 240,000 | CS4L the same |

The two windows are the two vm-00141's proposal named (its item 1): the window of 8 and the owner's window 4 times longer. The spread window (CS4w) is not run again.

A long life's first 60,000 ticks are the same life as the short one (the same seed, the same world, a constant learning rate, no schedule that knows the life's length), so at 20,000, 40,000 and 60,000 ticks there are three runs of each life: vm-00141's, the second run and the long life.

**Scored** (the exam's working set of the world slowed 4 times, the sharp dream, 16 dreamed ticks of the world not slowed, the parts regular, course and drift; on the RTX 4090):

- YCS4, YCS4L: at 20,000, 40,000 and 60,000 ticks, and on the life's own world (64 starts) at 60,000.
- CS4x, CS4Lx: every 20,000 ticks to 240,000, and on the life's own world at 240,000.
- **Beside them, at as much world time** (existing weights, no new life; mine): vm-00140's CS not slowed in its two runs of seed 1 (CS and YCS) at 10,000, 20,000, 30,000, 40,000, 50,000 and 60,000 ticks. A slowed life at tick 4 T has had the world time of the life not slowed at tick T.

## Readings, set before any life

**The yardstick.** For each number (the ticks the food and the poison are held in most dreams, the share held at dreamed tick 8, the share of the true way gone, the heading in px a tick and in degrees): the largest difference between the three runs of a life at 60,000 ticks, for each of the two windows. A difference between two windows in vm-00141 "stands" if it is larger than that in both lives; I shall say which do. The same at 20,000 and 40,000 ticks, where the lives climb fastest, is given beside it.

**As much world time** (each long life at 240,000 ticks against CS not slowed at 60,000 in its two runs: the food held for 9 and 10 ticks, off its heading by .217 and .185 px a tick; the poison for 11 and 10):

- **It catches up:** the food held for 8 ticks or more and its heading no further off than .217 px a tick plus the slowed world's yardstick.
- **It levels off below:** the food held for 6 ticks or fewer at 240,000, and the mean of the last three checkpoints (200,000 to 240,000) not better than the mean of the three before (140,000 to 180,000) by more than the yardstick, in the ticks held and in the heading.
- **Still rising:** neither. Then the report says by how much per 20,000 ticks, and a longer life is a question for the owner.

The pace, the heading and the poison are read the same way, each by itself. The curve of the life not slowed at as much world time stands beside every one.

## My expectations (written before any life)

- **The yardstick is wider than in the world not slowed.** At 60,000 ticks the three runs differ by up to a tick of either reach, by up to .10 of the food's pace and .15 of the poison's (the lives are in the middle of a climb), and by up to .10 px a tick of the food's heading (in vm-00141 CS4's heading went .509, .681 and .469 by its ticks). I expect the poison's 6 ticks against 4 to stand and the smaller differences between the windows not to.
- **CS4x at 240,000 ticks: the pace catches up, the heading does not.** The food goes .90 or more of its true way (not slowed .939). Its heading stays off by .40 to .47 px a tick (not slowed .217): in the life not slowed the heading was already .250 at 10,000 ticks and hardly moved after (.254, .217), so I do not expect ticks to buy it. The food held for 5 ticks (4 to 6), against 9. Chances as I see them: levels off below, two in three; still rising at the end, one in six; catches up, one in six.
- **CS4Lx at 240,000 ticks: ahead of CS4x, behind the life not slowed.** A window of 32 ticks spans as much of the food's way as 8 ticks of the world not slowed, and at 60,000 ticks the net had not learnt to use it (the heading .461 against .469). With four times the ticks I expect it to use some of it: the heading off by .33 to .42 px a tick, the food held for 6 ticks (5 to 7), the poison for 8 (7 to 9; not slowed 11, CS4x 6). That it reaches the food's 9 ticks: one chance in six.
- **So my answer to the question ("does a slow world just need more ticks?") beforehand is: for the pace yes, for the place no.**

## What it decides

- If a slowed life catches up with as much world time: a slower world costs ticks in proportion and nothing else, the dial can be turned further on the same build, and the comparison of windows in vm-00141 was a comparison of young lives.
- If it levels off below: the build is the limit at 4 times slower already, and the next step is one of vm-00141's (a dream that keeps a part of a pixel: the frame fed back soft with a loss on dreamed ticks, the code model in the slowed world, the owner's movement vectors; or a dream that does not roll a slow thing a tick at a time). Each needs the owner's word.

## Added on the way (2026-12-01, after the lives had started)

- **Every checkpoint is scored, not every second one** (mine; no new life). The first numbers were vm-00140's two runs of CS not slowed at 10,000 to 60,000 ticks, existing weights. Both runs hold the exam's food for 6 ticks at 10,000, 10 at 30,000, 6 at 40,000, 8 at 50,000 and 9 and 10 at 60,000: one checkpoint swings by up to 4 ticks, and the two runs swing together. So a checkpoint is a noisier reading of where a life stands than the plan took it to be, and the difference between runs at one tick does not show it. The lives' checkpoints are 10,000 ticks apart: all of them are scored (the long lives at 24 ticks, the three runs of each life to 60,000 at 6; vm-00141's CS4 and CS4L at 10,000, 30,000 and 50,000 into this experiment's folder, `make first`), and the report reads means over several checkpoints beside the reading set above, which stays as written.

## What came of it (2026-12-01)

Seed 1; the report has the numbers and their limits.

- **The yardstick.** Three runs of a slowed life hold the food for 4, 4 and 4 ticks (the window of 8) and 4, 5 and 5 (the window of 32) at 60,000 ticks; the shares held differ no more than in the world not slowed, the pace and the heading more. The poison's gain from the longer window stands; for the food three runs show a small gain where vm-00141's one run of each showed none.
- **As much world time.** With the window of 32 ticks no difference from the life not slowed is seen for the food from about 130,000 ticks on (8.2 ticks against 7.8, a difference of 0.4 ± 0.9); the poison comes level and ends about 2 ticks behind. With the window of 8 ticks the food levels off at about 5 ticks from 70,000 ticks on. By the readings set beforehand: "it catches up" for the window of 32 (the food), "it levels off below" for the window of 8.
- **My expectations:** right for the window of 8's reach, wrong for the window of 32 (I gave its catching up one chance in six) and for "the pace yes, the place no".
- **Found on the way:** a checkpoint of this CNN swings by up to 4 ticks of the food's reach, the same in two runs, so every checkpoint was scored and means read; and a part of the heading's error is a drift that all dreamed discs of a kind share, tied to the moment of the life, of which in the slowed world about a third goes with the way the life's own discs are moving at that tick.
- **An independent reader** recounted the numbers (one wrong, a range) and found several sentences of my first report too strong ("both in proportion", "catches up" without the poison and without a precision, "every dreamed disc", "follows the life's own discs", the transformer, the cause given as a finding); they were rewritten and the counts that answer it added.
- **Not tested:** a window between 8 and 32 ticks, the spread window run long, how the need grows with the slowing, the cause of the drift (memory in the CNN's update).

## Deliverables

- `visual-motor-agent/00142-slow-longer-life/`: `README.md` (the report), `Makefile` (lives, score, home, base, table, images, test), `images/`.
- The row in the topic README, the current state, `CLAUDE.md` (the yardstick of a slowed world, the pitfalls), `ARCHITECTURE.md` section 15, the root tables.
- Outputs: `~/data/research/visual-motor-agent/exp_00142/`.

## Limits known beforehand

- One seed; the CNN only (the transformer with the window of 32 runs at 5.4 ticks a second: a life of 240,000 ticks would take 12 hours); slowed 4 times only (slowed 16 times as much world time is 960,000 ticks).
- The three runs at 60,000 ticks share the seed, the world and the first weights; they differ by the card's arithmetic only. That is the yardstick vm-00136 to vm-00140 used.
- A long life at an early tick is compared with the life not slowed at a quarter of that tick: the same world time and four times the steps of learning.
- This plan is written before the lives start and is not committed before them (commits wait for the owner's word); a copy with its time on disk is kept beside the lives' logs (`exp_00142/plan_before_lives.md`).
