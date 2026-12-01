# vm-00142: A Slowed Life Run Twice, and Run for as Much World Time

**Date:** 2026-12-01
**Status:** Complete (seed 1; three runs of each life to 60,000 ticks, one to 240,000: a look, not a measurement)
**Source:** `exp/vm-00142` (code: `visual-motor-agent/dev/`; no new code: vm-00141's)
**Outputs:** `~/data/research/visual-motor-agent/exp_00142/`
**Task plan:** [`../tasks/00155-slow-longer-life.md`](../tasks/00155-slow-longer-life.md)

## Goal

The owner's time model (2026-11-30): one tick is about 1 ms of virtual time, so the worlds move far slower per tick. vm-00141 turned that dial two steps: the disc world slowed 4 and 16 times, the dream judged at equal distance travelled. Both models' dreams broke. Slowed 4 times the CNN that sees held the exam's food for 4 dreamed ticks where it holds it for 9 in the world not slowed.

That report could not say two things, and named both in its limits:

1. **What two runs of a slowed life differ by.** Every slowed life was run once. The differences between the windows (the poison held for 6 ticks with a window of 32 ticks against 4 with a window of 8) were read against a yardstick from the world not slowed.
2. **Whether a slow world just needs more ticks.** The slowed lives had as many ticks as the lives not slowed (60,000), a quarter of their world time, and were still changing when they ended: the pace was rising, the heading was not.

I proposed to settle these first, with no new code: a second run of the CNN slowed 4 times and a life run to as much world time (240,000 ticks). "That tells us whether a slow world just needs more ticks before we build anything." The owner (2026-12-01): "yes lets do #1 and #2" (#1 was committing vm-00141).

## In short

Seed 1. The CNN that sees, the disc world slowed 4 times, with a window of 8 ticks and with the owner's window of 32 ticks. A "tick" of a dream is a tick of the world not slowed: the same distance in every world.

- **With the window of 32 ticks the slowed life comes to dream the food as the life not slowed does.** Over the last quarter of its 240,000 ticks (six checkpoints) it holds the exam's food for 8.2 dreamed ticks (7 to 10), its heading off by .220 px a tick (9.7 degrees), .954 of the true way gone. The life not slowed, over the six moments of its two runs: 7.8 ticks (6 to 10), .250 px a tick (11.6 degrees), .917. The difference is 0.4 ticks with a standard error of 0.9: none is seen, to about a tick. It is level from about 130,000 ticks on, so it did not need all of as much world time. I had given this one chance in six.
- **Its poison is level for a while and then about 2 ticks behind:** held for 8.2 ticks (7 to 9) at 130,000 to 180,000 ticks and for 6.5 (5 to 8) after, against 8.5 (6 to 12) not slowed (a difference of −0.3 and then −2.0, each ± 1.1). I do not know whether that fall is the life's or the moment's.
- **With the window of 8 ticks it does not catch up: it levels off below.** From 70,000 ticks on the food is held for 5.5, 5.5 and 5.0 ticks by quarters of the life (2.8 ± 0.8 ticks behind the life not slowed at the end), off its heading by .387, .355 and .385 px a tick; the poison for 3.3, 3.8 and 3.5 ticks against 8.5.
- **So, slowed 4 times: a window of 8 ticks is not enough at any length tried, a window of 32 ticks is, and 60,000 ticks are too few** (at 60,000 ticks the window of 32 held the food for 4 to 5 ticks). A window between the two was not tried, and one slowing says nothing of how the need grows with the slowing.
- **The yardstick: three runs of one slowed life** (vm-00141's, a second run, the long life's first 60,000 ticks). At 60,000 ticks they hold the food for 4, 4 and 4 ticks with the window of 8 and for 4, 5 and 5 with the window of 32. The shares held differ between runs no more than in the world not slowed; the pace and the heading differ more (the food's heading by 2.9 and 6.2 degrees on average between two runs, against 0.9).
- **A correction to vm-00141.** It said the longer window does nothing for the CNN's food. That was one run of each, and its own pair differs by .002. The mean of three runs holds more food at dreamed tick 8 with the window of 32 at each of the four checkpoints from 30,000 to 60,000 ticks (.281 against .218 at 60,000), and the long life with the window of 32 is ahead at 17 of the 18 checkpoints after. The poison's gain stands (6, 6 and 6 ticks against 4, 4 and 4).
- **One checkpoint of this CNN says less than I had taken it to.** The life not slowed holds the exam's food for 6, 8, 10, 6, 8 and 9 ticks at 10,000 to 60,000 ticks, and its second run for 6, 6, 10, 6, 8 and 10: the two runs swing together, so the swing belongs to the moment of the life and two runs do not show it. vm-00140's and vm-00141's numbers for this CNN were single checkpoints. Here every checkpoint is scored (10,000 ticks apart) and means are read.
- **A part of the heading's error is a drift that all dreamed discs of a kind share** (found on the way; counts on the scored files). At a checkpoint the exam's dreamed food discs are all off the same way, whatever their own course, in all or all but one of the exam's 16 worlds; the poison discs share another vector. For the food it is a third of the squared heading error in the life not slowed (.14 and .16 px a tick), about two thirds in the slowed lives' first 60,000 ticks (.48 to .61 px a tick) and .39 after (.26 and .17). Two runs of a life have the same vector at the same tick (cosines .80 to 1.00), and the swing of a checkpoint goes with the drift's size (the ticks the food is held: a correlation of −.94 and −.97 in the life not slowed).
- **In the slowed world a part of that drift goes with the life's own discs.** Over the 24 checkpoints of each long life the food's drift goes with the mean velocity of the life's own two food discs at that tick (correlation .58 and .56): strongly in the first 60,000 ticks (.85 and .92, with a slope of .4), weaker after (.47 and .41, a slope of .12 and .07). It accounts for about a third of the drift's squared size. The poison's goes with the life's own poison discs over the last 10 ticks throughout (.72 and .64). The same discs' velocity 300 ticks earlier or later gives nothing. In the world not slowed (6 moments) the count does not show it for the food.
- **Why, I have a reading and no test.** This CNN learns from the newest tick only; its weights may come to hold the way the life's own things are moving just now. The transformer, whose update has memory in it, does not settle it: slowed 4 times its food drift is small (.09 and .10 px a tick against the CNN's .38 and .56), but in the world not slowed it is as large as the CNN's (.11 to .20 against .15).
- **The drift is not why the window of 8 falls short.** With the drift taken off, its heading is off by .298 px a tick after 60,000 ticks; the window of 32 by .208; the life not slowed by .205.
- **For the owner's time model:** one step of the dial is mended in the CNN by a window that covers as much world time, given a longer life. What the next steps ask is not known. If the window had to grow with the slowing, 1 ms a tick would ask for about 200 ticks, which is a guess from one point; and vm-00141's finding for the world slowed 16 times (a dream rolled on sharp frames keeps no part of a pixel) may overrule it. A cheaper window is not ruled in either: 8 frames spread 4 ticks apart were level with the window of 32 for the poison at 60,000 ticks in vm-00141 and not for the food, and were not run long.
- **Next, for the owner's word** (nothing started): the spread window for 240,000 ticks and a window of 16 (76 minutes together, no new code); memory in the CNN's update, to test whether the drift goes; then the dial's next step.

## What was run

No new code: vm-00141's (`dream_cnn.py`, `wm_measures.py`, tag `exp/vm-00141`). The CNN that sees (vm-00140's CS: `--tok 0 --extra 0 --sees 1`, 964,896 parameters; 971,808 with the window of 32), the disc world slowed 4 times (`--set env.slow=4`: the food disc moves .375 px a tick, the poison .1875), seed 1. The four lives ran together on the RTX 4090, as vm-00141's CNN lives had.

| Life | Window | Ticks | What it is |
|---|---|---|---|
| YCS4 | 8 ticks | 60,000 | a second run of vm-00141's CS4 |
| YCS4L | 32 ticks (`--window 32`) | 60,000 | a second run of vm-00141's CS4L |
| CS4x | 8 ticks | 240,000 | CS4 for as much world time as the life not slowed has at 60,000 ticks |
| CS4Lx | 32 ticks | 240,000 | CS4L the same |

- **Three runs of each life to 60,000 ticks.** A long life's first 60,000 ticks are the same life as the short one: the same seed, world and first weights, a constant learning rate, nothing that knows the life's length. So up to 60,000 ticks each window has three runs: vm-00141's, the second run and the long life. They differ by the card's arithmetic only, as the two runs of a life in vm-00136 to vm-00140.
- **The window of 32 ticks** is the owner's of vm-00141 ("lets for 4x slower world add 4x longer window to compare it with 1x speed"): it covers as much world time as 8 ticks of the world not slowed. vm-00141's third window (8 frames 4 ticks apart) was not run again.
- **Scored** on the exam's working set of the world slowed 4 times with the sharp dream (`pair`), 16 dreamed ticks of the world not slowed, the parts `regular`, `course` and `drift`, at every checkpoint a life keeps (10,000 ticks apart): the long lives at 24 ticks, the three runs of each life to 60,000 at 6. Each new life also on its own world (64 starts after its end) at its last tick. All on the RTX 4090.
- **Beside them, at as much world time** (existing weights; mine): vm-00140's CS not slowed in its two runs of seed 1, at 10,000 to 60,000 ticks of its life (6 checkpoints a run). A slowed life at tick 4 T has had as much world time as the life not slowed at tick T, and four times its steps of learning.
- **Changed on the way** (mine; said in the task plan when it was changed): the plan scored every second checkpoint. The first numbers, the life not slowed by its ticks, swung by up to 4 ticks of the food's reach from one checkpoint to the next (section 3), so every checkpoint was scored and means are read. The readings set beforehand are given as written too (section 5). No life was added.
- **Counted on the scored files** (scratch, no card; mine, added when the swing showed): the drift that the exam's dreamed discs share at a checkpoint, and the way the life's own discs were going before it (section 7).

**How the numbers count** (as in vm-00141). A slowed life is shown every world tick and dreams every world tick; the exam reads the dream at every 4th. So a "dreamed tick" is a tick of the world not slowed, the same distance travelled in every world, and a dream of 8 such ticks is rolled 32 times. "Held" means a disc found within 2 px of its true place; "held for n ticks" means that at each of the first n dreamed ticks at least half of the exam's discs of that kind are held. The ruler is a straight line through the last two recorded frames (4 world ticks apart in the slowed world). The pace (the share of the true way gone) and the heading (px a tick to the side, and degrees) are a straight line through the first 8 dreamed ticks of the discs that keep their course.

## Results

The exam is the working set of the world slowed 4 times: 256 starts in 16 worlds whose discs and dots no life has seen, 270 food discs and 310 poison discs on their course through dreamed tick 8 (294 and 342 in the world not slowed). Numbers in threes are vm-00141's run, the second run and the long life.

### 1. Three runs of one slowed life

| Three runs of one life at 60,000 ticks, the window of 8 ticks (the exam; the world slowed 4 times) | CS4 (vm-00141) | YCS4, its second run | CS4x, the long life at 60,000 ticks | the largest difference |
|---|---|---|---|---|
| One tick of the world not slowed ahead: skill against copy | .267 | .284 | .300 | .033 |
| The food held in most dreams for, ticks | 4 | 4 | 4 | 0 |
| The food held at dreamed tick 4, every disc | .611 | .541 | .605 | .070 |
| The food held at dreamed tick 8, every disc | .234 | .197 | .223 | .037 |
| The food held at dreamed tick 16, every disc | .057 | .039 | .049 | .018 |
| The food on its course: share of the true way gone | .776 | .742 | .780 | .038 |
| The food on its course: off its heading by, px a tick (rms) | .469 | .524 | .483 | .056 |
| The food on its course: its heading off by, degrees (rms) | 27.1 | 32.4 | 27.1 | 5.3 |
| The food on its course: held within 2 px at dreamed tick 8 | .237 | .185 | .222 | .052 |
| The poison held in most dreams for, ticks | 4 | 4 | 4 | 0 |
| The poison held at dreamed tick 4, every disc | .674 | .590 | .613 | .084 |
| The poison held at dreamed tick 8, every disc | .227 | .154 | .217 | .072 |
| The poison held at dreamed tick 16, every disc | .049 | .037 | .061 | .023 |
| The poison on its course: share of the true way gone | .576 | .473 | .566 | .103 |
| The poison on its course: off its heading by, px a tick (rms) | .340 | .281 | .340 | .059 |
| The poison on its course: its heading off by, degrees (rms) | 50.3 | 52.7 | 52.0 | 2.5 |
| The poison on its course: held within 2 px at dreamed tick 8 | .174 | .116 | .177 | .061 |
| Bright pixels of a frame at dreamed tick 16 | 820 | 830 | 842 | 23 |
| The exam's food discs on their course | 270 | 270 | 270 |  |

| Three runs of one life at 60,000 ticks, the window of 32 ticks (the exam; the world slowed 4 times) | CS4L (vm-00141) | YCS4L, its second run | CS4Lx, the long life at 60,000 ticks | the largest difference |
|---|---|---|---|---|
| One tick of the world not slowed ahead: skill against copy | .390 | .440 | .442 | .051 |
| The food held in most dreams for, ticks | 4 | 5 | 5 | 1 |
| The food held at dreamed tick 4, every disc | .604 | .729 | .705 | .125 |
| The food held at dreamed tick 8, every disc | .236 | .295 | .311 | .074 |
| The food held at dreamed tick 16, every disc | .064 | .088 | .070 | .023 |
| The food on its course: share of the true way gone | .770 | .852 | .842 | .082 |
| The food on its course: off its heading by, px a tick (rms) | .461 | .399 | .401 | .062 |
| The food on its course: its heading off by, degrees (rms) | 27.8 | 20.2 | 20.5 | 7.6 |
| The food on its course: held within 2 px at dreamed tick 8 | .248 | .337 | .293 | .089 |
| The poison held in most dreams for, ticks | 6 | 6 | 6 | 0 |
| The poison held at dreamed tick 4, every disc | .809 | .807 | .756 | .053 |
| The poison held at dreamed tick 8, every disc | .377 | .318 | .338 | .059 |
| The poison held at dreamed tick 16, every disc | .074 | .072 | .094 | .021 |
| The poison on its course: share of the true way gone | .784 | .698 | .760 | .086 |
| The poison on its course: off its heading by, px a tick (rms) | .277 | .265 | .284 | .019 |
| The poison on its course: its heading off by, degrees (rms) | 32.8 | 31.1 | 35.8 | 4.8 |
| The poison on its course: held within 2 px at dreamed tick 8 | .400 | .287 | .387 | .113 |
| Bright pixels of a frame at dreamed tick 16 | 813 | 840 | 807 | 33 |
| The exam's food discs on their course | 270 | 270 | 270 |  |

| The largest difference between the three runs of a life, by its ticks: the window of 8 ticks (the exam) | at 10,000 ticks | at 20,000 ticks | at 30,000 ticks | at 40,000 ticks | at 50,000 ticks | at 60,000 ticks | the largest of the six |
|---|---|---|---|---|---|---|---|
| The food held in most dreams for, ticks | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| The food held at dreamed tick 8, every disc | .006 | .033 | .018 | .055 | .016 | .037 | .055 |
| The food on its course: share of the true way gone | .087 | .126 | .055 | .048 | .042 | .038 | .126 |
| The food on its course: off its heading by, px a tick (rms) | .025 | .211 | .065 | .104 | .029 | .056 | .211 |
| The food on its course: its heading off by, degrees (rms) | 3.3 | 1.1 | 6.0 | 7.6 | 3.2 | 5.3 | 7.6 |
| The poison held in most dreams for, ticks | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| The poison held at dreamed tick 8, every disc | .012 | .039 | .043 | .014 | .023 | .072 | .072 |
| The poison on its course: share of the true way gone | .018 | .041 | .052 | .039 | .006 | .103 | .103 |
| The poison on its course: off its heading by, px a tick (rms) | .035 | .056 | .027 | .079 | .071 | .059 | .079 |
| The poison on its course: its heading off by, degrees (rms) | 0.7 | 5.6 | 3.7 | 10.0 | 13.5 | 2.5 | 13.5 |
| One tick of the world not slowed ahead: skill against copy | .012 | .060 | .005 | .028 | .022 | .033 | .060 |

| The largest difference between the three runs of a life, by its ticks: the window of 32 ticks (the exam) | at 10,000 ticks | at 20,000 ticks | at 30,000 ticks | at 40,000 ticks | at 50,000 ticks | at 60,000 ticks | the largest of the six |
|---|---|---|---|---|---|---|---|
| The food held in most dreams for, ticks | 0 | 1 | 0 | 1 | 1 | 1 | 1 |
| The food held at dreamed tick 8, every disc | .004 | .014 | .006 | .113 | .135 | .074 | .135 |
| The food on its course: share of the true way gone | .138 | .078 | .084 | .173 | .045 | .082 | .173 |
| The food on its course: off its heading by, px a tick (rms) | .024 | .033 | .009 | .070 | .080 | .062 | .080 |
| The food on its course: its heading off by, degrees (rms) | 10.9 | 18.5 | 5.1 | 9.2 | 4.4 | 7.6 | 18.5 |
| The poison held in most dreams for, ticks | 0 | 1 | 0 | 0 | 0 | 0 | 1 |
| The poison held at dreamed tick 8, every disc | .057 | .000 | .045 | .041 | .092 | .059 | .092 |
| The poison on its course: share of the true way gone | .070 | .019 | .098 | .076 | .102 | .086 | .102 |
| The poison on its course: off its heading by, px a tick (rms) | .066 | .058 | .097 | .054 | .070 | .019 | .097 |
| The poison on its course: its heading off by, degrees (rms) | 4.2 | 10.9 | 8.0 | 10.9 | 1.3 | 4.8 | 10.9 |
| One tick of the world not slowed ahead: skill against copy | .047 | .026 | .031 | .077 | .023 | .051 | .077 |

- **The ticks held hardly differ between runs:** the food 4, 4 and 4 ticks with the window of 8 and 4, 5 and 5 with the window of 32; the poison 4, 4 and 4, and 6, 6 and 6. At no checkpoint to 60,000 ticks do three runs differ by more than a tick.
- **At 60,000 ticks** the food held at dreamed tick 8 differs by up to .037 (the window of 8) and .074 (32), its pace by .038 and .082, its heading by .056 and .062 px a tick (5.3 and 7.6 degrees), the poison's pace by .103 and .086. Over the six checkpoints the largest are .055 and .135 of the food held at tick 8, .126 and .173 of its pace, and .211 and .080 px a tick of its heading.

Like for like with the world not slowed (the mean difference between two runs at one tick, over the six checkpoints):

| The mean difference between two runs of a life at one tick, over its six checkpoints to 60,000 ticks (the exam) | slowed 4 times, window 8 (three runs) | slowed 4 times, window 32 (three runs) | not slowed (two runs) |
|---|---|---|---|
| The food: held in most dreams for, ticks | 0.00 | 0.44 | 0.50 |
| The food: held at dreamed tick 8 | .018 | .038 | .047 |
| The food: share of the true way gone | .044 | .067 | .012 |
| The food: off its heading by, px a tick | .054 | .031 | .027 |
| The food: heading off by, degrees | 2.9 | 6.2 | 0.9 |
| The poison: held in most dreams for, ticks | 0.00 | 0.11 | 0.67 |
| The poison: held at dreamed tick 8 | .023 | .033 | .039 |
| The poison: share of the true way gone | .029 | .050 | .031 |
| The poison: off its heading by, px a tick | .036 | .040 | .006 |
| The poison: heading off by, degrees | 4.0 | 4.5 | 2.2 |

- **The pace and the heading differ more between runs than in the world not slowed; the shares held and the ticks held do not.** The food's pace differs by .044 and .067 on average against .012, its heading by 2.9 and 6.2 degrees against 0.9; the food held at tick 8 by .018 and .038 against .047, the ticks held by 0 and .44 against .50.
- **The runs go up and down together.** By their ticks the three runs of the window of 8 go .783, .715 and .696 of the food's way at 10,000 ticks, .409, .535 and .450 at 20,000 and .793, .799 and .835 at 50,000: a checkpoint differs from the next by far more than a run from a run (section 3).

| The three runs by their ticks: the window of 8 ticks (the exam) | at 10,000 ticks | at 20,000 ticks | at 30,000 ticks | at 40,000 ticks | at 50,000 ticks | at 60,000 ticks |
|---|---|---|---|---|---|---|
| CS4: the food held in most dreams for, ticks | 1 | 2 | 3 | 3 | 4 | 4 |
| YCS4: the food held in most dreams for, ticks | 1 | 2 | 3 | 3 | 4 | 4 |
| CS4x: the food held in most dreams for, ticks | 1 | 2 | 3 | 3 | 4 | 4 |
| CS4: the food on its course: share of the true way gone | .783 | .409 | .592 | .592 | .793 | .776 |
| YCS4: the food on its course: share of the true way gone | .715 | .535 | .584 | .640 | .799 | .742 |
| CS4x: the food on its course: share of the true way gone | .696 | .450 | .639 | .615 | .835 | .780 |
| CS4: the food on its course: off its heading by, px a tick (rms) | .938 | .509 | .655 | .681 | .477 | .469 |
| YCS4: the food on its course: off its heading by, px a tick (rms) | .913 | .720 | .650 | .579 | .447 | .524 |
| CS4x: the food on its course: off its heading by, px a tick (rms) | .913 | .565 | .590 | .577 | .471 | .483 |
| CS4: the poison held in most dreams for, ticks | 2 | 3 | 3 | 3 | 3 | 4 |
| YCS4: the poison held in most dreams for, ticks | 2 | 3 | 3 | 3 | 3 | 4 |
| CS4x: the poison held in most dreams for, ticks | 2 | 3 | 3 | 3 | 3 | 4 |
| CS4: the poison on its course: share of the true way gone | .218 | .145 | .319 | .278 | .242 | .576 |
| YCS4: the poison on its course: share of the true way gone | .233 | .186 | .293 | .242 | .241 | .473 |
| CS4x: the poison on its course: share of the true way gone | .215 | .159 | .267 | .239 | .247 | .566 |
| CS4: the poison on its course: off its heading by, px a tick (rms) | .431 | .138 | .279 | .267 | .149 | .340 |
| YCS4: the poison on its course: off its heading by, px a tick (rms) | .466 | .194 | .272 | .217 | .161 | .281 |
| CS4x: the poison on its course: off its heading by, px a tick (rms) | .441 | .142 | .252 | .188 | .220 | .340 |

| The three runs by their ticks: the window of 32 ticks (the exam) | at 10,000 ticks | at 20,000 ticks | at 30,000 ticks | at 40,000 ticks | at 50,000 ticks | at 60,000 ticks |
|---|---|---|---|---|---|---|
| CS4L: the food held in most dreams for, ticks | 1 | 2 | 3 | 4 | 5 | 4 |
| YCS4L: the food held in most dreams for, ticks | 1 | 1 | 3 | 5 | 5 | 5 |
| CS4Lx: the food held in most dreams for, ticks | 1 | 2 | 3 | 4 | 6 | 5 |
| CS4L: the food on its course: share of the true way gone | .793 | .231 | .651 | .652 | .827 | .770 |
| YCS4L: the food on its course: share of the true way gone | .771 | .177 | .567 | .825 | .845 | .852 |
| CS4Lx: the food on its course: share of the true way gone | .656 | .256 | .577 | .771 | .872 | .842 |
| CS4L: the food on its course: off its heading by, px a tick (rms) | .903 | .313 | .545 | .432 | .350 | .461 |
| YCS4L: the food on its course: off its heading by, px a tick (rms) | .900 | .301 | .545 | .399 | .336 | .399 |
| CS4Lx: the food on its course: off its heading by, px a tick (rms) | .879 | .280 | .553 | .468 | .270 | .401 |
| CS4L: the poison held in most dreams for, ticks | 2 | 3 | 3 | 4 | 4 | 6 |
| YCS4L: the poison held in most dreams for, ticks | 2 | 2 | 3 | 4 | 4 | 6 |
| CS4Lx: the poison held in most dreams for, ticks | 2 | 2 | 3 | 4 | 4 | 6 |
| CS4L: the poison on its course: share of the true way gone | .168 | .113 | .315 | .368 | .322 | .784 |
| YCS4L: the poison on its course: share of the true way gone | .238 | .094 | .217 | .345 | .369 | .698 |
| CS4Lx: the poison on its course: share of the true way gone | .189 | .095 | .298 | .421 | .424 | .760 |
| CS4L: the poison on its course: off its heading by, px a tick (rms) | .305 | .154 | .348 | .258 | .117 | .277 |
| YCS4L: the poison on its course: off its heading by, px a tick (rms) | .351 | .163 | .251 | .204 | .144 | .265 |
| CS4Lx: the poison on its course: off its heading by, px a tick (rms) | .286 | .105 | .273 | .218 | .187 | .284 |

### 2. The two windows, with three runs

| The window of 32 ticks against the window of 8 at 60,000 ticks (the exam) | window 8, its three runs | window 32, its three runs | vm-00141's difference (32 less 8) | the larger of the two lives' largest differences | vm-00141's difference is larger than that | the three runs of one are all above or all below the other's | the difference of the means of three |
|---|---|---|---|---|---|---|---|
| The food held in most dreams for, ticks | 4 to 4 | 4 to 5 | 0 | 1 | no | no | 0.7 |
| The food held at dreamed tick 8, every disc | .197 to .234 | .236 to .311 | .002 | .074 | no | yes | .062 |
| The food on its course: share of the true way gone | .742 to .780 | .770 to .852 | −.006 | .082 | no | no | .055 |
| The food on its course: off its heading by, px a tick (rms) | .469 to .524 | .399 to .461 | −.007 | .062 | no | yes | −.072 |
| The food on its course: its heading off by, degrees (rms) | 27.1 to 32.4 | 20.2 to 27.8 | 0.7 | 7.6 | no | no | −6.1 |
| The poison held in most dreams for, ticks | 4 to 4 | 6 to 6 | 2 | 0 | yes | yes | 2.0 |
| The poison held at dreamed tick 8, every disc | .154 to .227 | .318 to .377 | .150 | .072 | yes | yes | .145 |
| The poison on its course: share of the true way gone | .473 to .576 | .698 to .784 | .208 | .103 | yes | yes | .209 |
| The poison on its course: off its heading by, px a tick (rms) | .281 to .340 | .265 to .284 | −.063 | .059 | yes | no | −.045 |
| The poison on its course: its heading off by, degrees (rms) | 50.3 to 52.7 | 31.1 to 35.8 | −17.4 | 4.8 | yes | yes | −18.4 |
| One tick of the world not slowed ahead: skill against copy | .267 to .300 | .390 to .442 | .123 | .051 | yes | yes | .140 |

| The two windows by their ticks to 60,000: the mean of the three runs (the exam) | at 10,000 ticks | at 20,000 ticks | at 30,000 ticks | at 40,000 ticks | at 50,000 ticks | at 60,000 ticks |
|---|---|---|---|---|---|---|
| Window 8, the mean of three runs: the food held at dreamed tick 8 | .033 | .058 | .076 | .120 | .193 | .218 |
| Window 32, the mean of three runs: the food held at dreamed tick 8 | .035 | .040 | .095 | .182 | .323 | .281 |
| Window 8, the mean of three runs: the food off its heading by, px a tick | .921 | .598 | .632 | .612 | .465 | .492 |
| Window 32, the mean of three runs: the food off its heading by, px a tick | .894 | .298 | .548 | .433 | .318 | .421 |
| Window 8, the mean of three runs: the food held in most dreams for, ticks | 1.00 | 2.00 | 3.00 | 3.00 | 4.00 | 4.00 |
| Window 32, the mean of three runs: the food held in most dreams for, ticks | 1.00 | 1.67 | 3.00 | 4.33 | 5.33 | 4.67 |

- **The poison's gain from the longer window stands.** At 60,000 ticks it is held for 6, 6 and 6 ticks against 4, 4 and 4, at dreamed tick 8 in .318 to .377 of the dreams against .154 to .227, and goes .698 to .784 of its way against .473 to .576. vm-00141's differences (2 ticks, .150, .208) are larger than what three runs of either life differ by.
- **The food gains a little too, which vm-00141's one run of each did not show.** vm-00141's own pair at 60,000 ticks is .236 against .234 of the food held at dreamed tick 8; its CS4L was the weakest of three runs for the food (held for 4 ticks, its heading off by .461 px a tick; the two others 5 and 5 ticks, .399 and .401). The mean of the three runs is higher with the window of 32 at each checkpoint from 30,000 to 60,000 ticks (.095, .182, .323 and .281 against .076, .120, .193 and .218), and its heading nearer (.548, .433, .318 and .421 px a tick against .632, .612, .465 and .492). At 10,000 and 20,000 ticks the windows are level or the longer one behind in what is held.
- The three runs at one tick go together, so these are four moments, not twelve. The long lives add 18: from 70,000 ticks on the window of 32 holds more food at tick 8 at 17 of 18 checkpoints and the poison for more ticks at 18 of 18 (section 4).
- So vm-00141's sentence "nothing for the CNN's food" is withdrawn: at 60,000 ticks the longer window is a little ahead for the food and clearly ahead for the poison.

### 3. What one checkpoint says

The life not slowed (vm-00140's CS, existing weights) at every checkpoint of its two runs:

| CS not slowed by its ticks, its two runs: the food (the exam) | held in most dreams for, ticks, first run | held in most dreams for, ticks, second run | held at dreamed tick 8, first run | held at dreamed tick 8, second run | share of the true way gone, first run | share of the true way gone, second run | off its heading by, px a tick, first run | off its heading by, px a tick, second run | heading off by, degrees, first run | heading off by, degrees, second run |
|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 6 | 6 | .330 | .303 | .831 | .862 | .250 | .278 | 12.2 | 12.6 |
| 20,000 | 8 | 6 | .510 | .361 | .956 | .951 | .254 | .328 | 10.5 | 13.2 |
| 30,000 | 10 | 10 | .648 | .648 | .933 | .931 | .181 | .171 | 8.3 | 8.0 |
| 40,000 | 6 | 6 | .355 | .340 | .907 | .895 | .325 | .327 | 15.2 | 15.6 |
| 50,000 | 8 | 8 | .549 | .584 | .930 | .918 | .248 | .233 | 12.3 | 12.0 |
| 60,000 | 9 | 10 | .613 | .668 | .939 | .951 | .218 | .185 | 10.4 | 9.2 |

| CS not slowed by its ticks, its two runs: the poison (the exam) | held in most dreams for, ticks, first run | held in most dreams for, ticks, second run | held at dreamed tick 8, first run | held at dreamed tick 8, second run | share of the true way gone, first run | share of the true way gone, second run | off its heading by, px a tick, first run | off its heading by, px a tick, second run | heading off by, degrees, first run | heading off by, degrees, second run |
|---|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 6 | 7 | .387 | .449 | .641 | .688 | .152 | .161 | 22.0 | 19.2 |
| 20,000 | 7 | 6 | .445 | .375 | .788 | .740 | .234 | .248 | 25.6 | 27.9 |
| 30,000 | 9 | 10 | .641 | .652 | .806 | .835 | .167 | .166 | 18.5 | 17.4 |
| 40,000 | 6 | 6 | .402 | .355 | .728 | .670 | .237 | .240 | 29.1 | 34.3 |
| 50,000 | 12 | 12 | .736 | .760 | .995 | .994 | .156 | .153 | 12.4 | 12.2 |
| 60,000 | 11 | 10 | .725 | .707 | .888 | .887 | .156 | .160 | 16.2 | 14.8 |

- **A checkpoint swings by up to 4 ticks, and the two runs swing together.** The food is held for 6, 8, 10, 6, 8 and 9 ticks at 10,000 to 60,000 ticks of the first run and for 6, 6, 10, 6, 8 and 10 of the second; its heading is off by .181 and .171 px a tick at 30,000 ticks and by .325 and .327 at 40,000. The poison is held for 6, 7, 9, 6, 12 and 11 ticks, and 7, 6, 10, 6, 12 and 10.
- **So the difference between two runs at one tick is not the uncertainty of a checkpoint.** It measures the card's arithmetic. What a checkpoint says of where a life stands also depends on the moment of the life it was taken at, and that is the same in every run of that life. A part of why is in section 7.
- **vm-00140's and vm-00141's numbers for this CNN were single checkpoints at 60,000 ticks** ("the food held for 9, 10 and 9 ticks"). Over the six checkpoints of the two runs it is 7.8 ticks (6 to 10).
- **The life not slowed is not steady at the next frame either:** on the exam its picture of the next tick beats copy by .417, .436, .411, .323, .282 and .257 at its six checkpoints (the second run the same to .014).

| How much one checkpoint says (the exam) | CS4x, its 12 checkpoints from 130,000 ticks: standard deviation | CS4x: the least to the most | CS4Lx, its 12 checkpoints from 130,000 ticks: standard deviation | CS4Lx: the least to the most | CS not slowed, 30,000 to 60,000 ticks: the least to the most | its second run | CS not slowed: the largest difference between its two runs at one tick (six ticks) | the slowed lives: the largest difference between three runs at one tick (30,000 to 60,000 ticks, both windows) |
|---|---|---|---|---|---|---|---|---|
| The food held in most dreams for, ticks | 1.06 | 4 to 7 | 0.98 | 7 to 10 | 6 to 10 | 6 to 10 | 2 | 1 |
| The food held at dreamed tick 8, every disc | .093 | .141 to .428 | .066 | .436 to .676 | .355 to .648 | .340 to .668 | .148 | .135 |
| The food on its course: share of the true way gone | .052 | .705 to .895 | .021 | .912 to .973 | .907 to .939 | .895 to .951 | .031 | .173 |
| The food on its course: off its heading by, px a tick (rms) | .070 | .280 to .489 | .031 | .170 to .279 | .181 to .325 | .171 to .327 | .074 | .104 |
| The food on its course: its heading off by, degrees (rms) | 5.15 | 15.5 to 31.7 | 1.47 | 7.8 to 13.2 | 8.3 to 15.2 | 8.0 to 15.6 | 2.8 | 9.2 |
| The poison held in most dreams for, ticks | 0.49 | 3 to 4 | 1.30 | 5 to 9 | 6 to 12 | 6 to 12 | 1 | 0 |
| The poison held at dreamed tick 8, every disc | .020 | .115 to .172 | .098 | .340 to .627 | .402 to .736 | .355 to .760 | .070 | .092 |
| The poison on its course: share of the true way gone | .061 | .266 to .473 | .076 | .601 to .866 | .728 to .995 | .670 to .994 | .058 | .103 |
| The poison on its course: off its heading by, px a tick (rms) | .066 | .218 to .420 | .023 | .159 to .231 | .156 to .237 | .153 to .240 | .014 | .097 |
| The poison on its course: its heading off by, degrees (rms) | 10.79 | 48.1 to 88.3 | 5.40 | 16.5 to 32.9 | 12.4 to 29.1 | 12.2 to 34.3 | 5.2 | 13.5 |
| One tick of the world not slowed ahead: skill against copy | .030 | .236 to .336 | .022 | .369 to .443 | .257 to .411 | .261 to .412 | .014 | .077 |

- Late in the long lives the food is held for 4 to 7 ticks from one checkpoint to the next with the window of 8 (a standard deviation of 1.06 ticks over the 12 checkpoints from 130,000) and for 7 to 10 with the window of 32 (.98).

### 4. As much world time

![The long lives by their world time beside the life not slowed](images/world_time.png)

*The two long lives slowed 4 times and the two runs of the life not slowed (the second dashed), by world time: a slowed life's tick 240,000 stands at 60,000. Open circles: the two other runs of each slowed life. Dotted: a ruler through the last two frames.*

| The long lives' first and last quarter beside the life not slowed: the mean of the checkpoints (the least to the most) | CS4x, 10,000 to 60,000 ticks | CS4x, 190,000 to 240,000 ticks | CS4Lx, 10,000 to 60,000 ticks | CS4Lx, 190,000 to 240,000 ticks | CS not slowed, 10,000 to 60,000 ticks, both runs | CS not slowed, 40,000 to 60,000 ticks, both runs |
|---|---|---|---|---|---|---|
| The food held in most dreams for, ticks | 2.8 (1 to 4) | 5.0 (4 to 6) | 3.5 (1 to 6) | 8.2 (7 to 10) | 7.8 (6 to 10) | 7.8 (6 to 10) |
| The food held at dreamed tick 8, every disc | .119 (.029 to .223) | .257 (.141 to .350) | .175 (.037 to .404) | .539 (.436 to .637) | .493 (.303 to .668) | .518 (.340 to .668) |
| The food on its course: share of the true way gone | .669 (.450 to .835) | .801 (.748 to .847) | .662 (.256 to .872) | .954 (.930 to .973) | .917 (.831 to .956) | .924 (.895 to .951) |
| The food on its course: off its heading by, px a tick (rms) | .600 (.471 to .913) | .385 (.329 to .457) | .475 (.270 to .879) | .220 (.170 to .279) | .250 (.171 to .328) | .256 (.185 to .327) |
| The food on its course: its heading off by, degrees (rms) | 36.9 (22.7 to 51.1) | 22.7 (17.6 to 25.4) | 33.0 (13.3 to 54.3) | 9.7 (7.8 to 13.2) | 11.6 (8.0 to 15.6) | 12.4 (9.2 to 15.6) |
| The poison held in most dreams for, ticks | 3.0 (2 to 4) | 3.5 (3 to 4) | 3.5 (2 to 6) | 6.5 (5 to 8) | 8.5 (6 to 12) | 9.5 (6 to 12) |
| The poison held at dreamed tick 8, every disc | .086 (.031 to .217) | .146 (.125 to .170) | .136 (.016 to .338) | .428 (.340 to .576) | .553 (.355 to .760) | .614 (.355 to .760) |
| The poison on its course: share of the true way gone | .282 (.159 to .566) | .359 (.266 to .417) | .365 (.095 to .760) | .754 (.601 to .866) | .805 (.641 to .995) | .860 (.670 to .995) |
| The poison on its course: off its heading by, px a tick (rms) | .264 (.142 to .441) | .319 (.218 to .420) | .225 (.105 to .286) | .207 (.176 to .231) | .186 (.152 to .248) | .184 (.153 to .240) |
| The poison on its course: its heading off by, degrees (rms) | 69.9 (52.0 to 94.5) | 68.0 (56.4 to 88.3) | 62.8 (35.8 to 92.3) | 26.6 (18.9 to 32.9) | 20.8 (12.2 to 34.3) | 19.8 (12.2 to 34.3) |
| One tick of the world not slowed ahead: skill against copy | .209 (−.003 to .307) | .286 (.240 to .314) | .268 (.022 to .442) | .408 (.369 to .436) | .354 (.257 to .436) | .287 (.257 to .327) |

| A slowed life's quarter less the life not slowed, with the standard error of the difference (six checkpoints against the six moments of the life not slowed, each the mean of its two runs; the checkpoints taken as independent) | CS4Lx, 130,000 to 180,000 ticks | CS4Lx, 190,000 to 240,000 ticks | CS4x, 130,000 to 180,000 ticks | CS4x, 190,000 to 240,000 ticks | the life not slowed: its mean and standard error |
|---|---|---|---|---|---|
| The food: held in most dreams for, ticks | 0.8 ± 0.8 | 0.4 ± 0.9 | −2.2 ± 0.9 | −2.8 ± 0.8 | 7.8 ± 0.7 |
| The food: held at dreamed tick 8 | .088 ± .064 | .047 ± .067 | −.197 ± .074 | −.235 ± .069 | .493 ± .060 |
| The food: off its heading by, px a tick | −.045 ± .024 | −.029 ± .028 | .106 ± .043 | .135 ± .030 | .250 ± .023 |
| The food: share of the true way gone | .020 ± .018 | .037 ± .018 | −.104 ± .031 | −.116 ± .023 | .917 ± .016 |
| The poison: held in most dreams for, ticks | −0.3 ± 1.1 | −2.0 ± 1.1 | −4.7 ± 1.0 | −5.0 ± 1.0 | 8.5 ± 1.0 |
| The poison: held at dreamed tick 8 | −.007 ± .075 | −.125 ± .077 | −.403 ± .070 | −.406 ± .069 | .553 ± .069 |
| The poison: off its heading by, px a tick | −.005 ± .018 | .021 ± .020 | .091 ± .026 | .134 ± .036 | .186 ± .017 |
| The poison: share of the true way gone | .000 ± .054 | −.051 ± .063 | −.406 ± .055 | −.446 ± .056 | .805 ± .050 |

- **With the window of 32 ticks no difference from the life not slowed is seen for the food.** Over its last six checkpoints (190,000 to 240,000 ticks) the slowed life holds the food for 8.2 ticks (7 to 10), at dreamed tick 8 in .539 of the dreams, .954 of the true way gone, its heading off by .220 px a tick (9.7 degrees). The life not slowed: 7.8 ticks (6 to 10), .493, .917, .250 px a tick (11.6 degrees). The differences are 0.4 ± 0.9 ticks, .047 ± .067 of the food held at tick 8 and −.029 ± .028 px a tick of the heading. The life not slowed is six moments (its two runs go together), so each mean is good to about a tick.
- **With the window of 8 ticks the slowed life is behind:** 5.0 ticks (4 to 6), 2.8 ± 0.8 behind; .257 at tick 8; .801 of the way; .385 px a tick (22.7 degrees).
- **The poison with the window of 32 is level in the third quarter and behind in the last:** 8.2 ticks (7 to 9) and then 6.5 (5 to 8), against 8.5 (6 to 12) not slowed: −0.3 ± 1.1 and −2.0 ± 1.1 ticks; at tick 8 in .546 and then .428 of the dreams against .553. With the window of 8: 3.5 ticks (3 to 4), 5.0 ± 1.0 behind.
- **The next frame** (one tick of the world not slowed ahead, against copy): .408 with the window of 32 and .286 with the window of 8, against .354 not slowed (.257 to .436 by its checkpoints, falling with its ticks: section 3).

**The two exams are different draws.** They have the same number of starts, and discs of the same sizes, on different courses. By a ruler, which is no model, the slowed exam is a little the harder:

| The two exams by a ruler, which is no model | the exam of the world not slowed | the exam of the world slowed 4 times |
|---|---|---|
| A ruler through the last 2 recorded frames: the food held at dreamed tick 8 | .635 | .590 |
| A ruler through the last 2 recorded frames holds the food for, ticks | 10 | 10 |
| The food discs on their course through dreamed tick 8 | 294 | 270 |
| A ruler through the last 2 recorded frames: the poison held at dreamed tick 8 | .750 | .705 |
| A ruler through the last 2 recorded frames holds the poison for, ticks | 13 | 12 |
| The poison discs on their course through dreamed tick 8 | 342 | 310 |

- A ruler through the last two frames holds the food at dreamed tick 8 in .635 of the cases on the exam not slowed and in .590 on the slowed one, the poison in .750 and .705 (for 13 ticks and 12). That works against the slowed lives, so it does not make them look level; it may be a part of the poison's shortfall.

By quarters of the life (six checkpoints each), and by stretches of 30,000 ticks:

| CS4x by quarters of its life: the mean of six checkpoints (the least to the most) | 10,000 to 60,000 ticks (2,500 to 15,000 of world time) | 70,000 to 120,000 ticks (17,500 to 30,000 of world time) | 130,000 to 180,000 ticks (32,500 to 45,000 of world time) | 190,000 to 240,000 ticks (47,500 to 60,000 of world time) |
|---|---|---|---|---|
| The food held in most dreams for, ticks | 2.8 (1 to 4) | 5.5 (4 to 7) | 5.5 (4 to 7) | 5.0 (4 to 6) |
| The food held at dreamed tick 8, every disc | .119 (.029 to .223) | .299 (.199 to .443) | .295 (.158 to .428) | .257 (.141 to .350) |
| The food on its course: share of the true way gone | .669 (.450 to .835) | .855 (.758 to .931) | .813 (.705 to .895) | .801 (.748 to .847) |
| The food on its course: off its heading by, px a tick (rms) | .600 (.471 to .913) | .387 (.289 to .467) | .355 (.280 to .489) | .385 (.329 to .457) |
| The food on its course: its heading off by, degrees (rms) | 36.9 (22.7 to 51.1) | 20.1 (13.2 to 31.9) | 20.6 (15.5 to 31.7) | 22.7 (17.6 to 25.4) |
| The poison held in most dreams for, ticks | 3.0 (2 to 4) | 3.3 (3 to 4) | 3.8 (3 to 4) | 3.5 (3 to 4) |
| The poison held at dreamed tick 8, every disc | .086 (.031 to .217) | .110 (.053 to .154) | .150 (.115 to .172) | .146 (.125 to .170) |
| The poison on its course: share of the true way gone | .282 (.159 to .566) | .341 (.216 to .459) | .399 (.320 to .473) | .359 (.266 to .417) |
| The poison on its course: off its heading by, px a tick (rms) | .264 (.142 to .441) | .271 (.215 to .369) | .277 (.218 to .347) | .319 (.218 to .420) |
| The poison on its course: its heading off by, degrees (rms) | 69.9 (52.0 to 94.5) | 63.1 (43.4 to 75.1) | 59.6 (48.1 to 70.1) | 68.0 (56.4 to 88.3) |
| One tick of the world not slowed ahead: skill against copy | .209 (−.003 to .307) | .336 (.272 to .375) | .297 (.236 to .336) | .286 (.240 to .314) |

| CS4Lx by quarters of its life: the mean of six checkpoints (the least to the most) | 10,000 to 60,000 ticks (2,500 to 15,000 of world time) | 70,000 to 120,000 ticks (17,500 to 30,000 of world time) | 130,000 to 180,000 ticks (32,500 to 45,000 of world time) | 190,000 to 240,000 ticks (47,500 to 60,000 of world time) |
|---|---|---|---|---|
| The food held in most dreams for, ticks | 3.5 (1 to 6) | 6.3 (4 to 8) | 8.5 (8 to 10) | 8.2 (7 to 10) |
| The food held at dreamed tick 8, every disc | .175 (.037 to .404) | .400 (.189 to .561) | .580 (.516 to .676) | .539 (.436 to .637) |
| The food on its course: share of the true way gone | .662 (.256 to .872) | .895 (.819 to .951) | .937 (.912 to .973) | .954 (.930 to .973) |
| The food on its course: off its heading by, px a tick (rms) | .475 (.270 to .879) | .331 (.223 to .504) | .204 (.174 to .225) | .220 (.170 to .279) |
| The food on its course: its heading off by, degrees (rms) | 33.0 (13.3 to 54.3) | 15.7 (9.3 to 27.1) | 9.2 (7.9 to 10.3) | 9.7 (7.8 to 13.2) |
| The poison held in most dreams for, ticks | 3.5 (2 to 6) | 6.0 (5 to 7) | 8.2 (7 to 9) | 6.5 (5 to 8) |
| The poison held at dreamed tick 8, every disc | .136 (.016 to .338) | .348 (.215 to .465) | .546 (.428 to .627) | .428 (.340 to .576) |
| The poison on its course: share of the true way gone | .365 (.095 to .760) | .688 (.517 to .769) | .805 (.748 to .854) | .754 (.601 to .866) |
| The poison on its course: off its heading by, px a tick (rms) | .225 (.105 to .286) | .202 (.170 to .246) | .180 (.159 to .197) | .207 (.176 to .231) |
| The poison on its course: its heading off by, degrees (rms) | 62.8 (35.8 to 92.3) | 27.3 (22.6 to 35.3) | 20.0 (16.5 to 25.8) | 26.6 (18.9 to 32.9) |
| One tick of the world not slowed ahead: skill against copy | .268 (.022 to .442) | .413 (.364 to .464) | .425 (.412 to .443) | .408 (.369 to .436) |

| The long lives by stretches of 30,000 ticks (three checkpoints each; the exam) | to 30,000 | to 60,000 | to 90,000 | to 120,000 | to 150,000 | to 180,000 | to 210,000 | to 240,000 |
|---|---|---|---|---|---|---|---|---|
| CS4Lx: the food held in most dreams for, ticks | 2.0 | 5.0 | 7.0 | 5.7 | 8.7 | 8.3 | 8.0 | 8.3 |
| CS4x: the food held in most dreams for, ticks | 2.0 | 3.7 | 5.7 | 5.3 | 5.7 | 5.3 | 5.0 | 5.0 |
| CS4Lx: the food off its heading by, px a tick | .571 | .380 | .295 | .367 | .207 | .202 | .221 | .220 |
| CS4x: the food off its heading by, px a tick | .689 | .510 | .376 | .398 | .358 | .353 | .365 | .404 |
| CS4Lx: the poison held in most dreams for, ticks | 2.3 | 4.7 | 6.0 | 6.0 | 7.3 | 9.0 | 6.3 | 6.7 |
| CS4x: the poison held in most dreams for, ticks | 2.7 | 3.3 | 3.7 | 3.0 | 3.7 | 4.0 | 3.7 | 3.3 |

- **The window of 8 is where it stays from 70,000 ticks on:** the food held for 5.5, 5.5 and 5.0 ticks in the last three quarters, its heading off by .387, .355 and .385 px a tick, .855, .813 and .801 of the way; the poison for 3.3, 3.8 and 3.5 ticks, .341, .399 and .359 of its way.
- **The window of 32 is level from about 130,000 ticks:** the food held for 3.5, 6.3, 8.5 and 8.2 ticks by quarters; by stretches of 30,000 ticks 2.0, 5.0, 7.0, 5.7, 8.7, 8.3, 8.0 and 8.3. Its heading is off by .475, .331, .204 and .220 px a tick. So it did not take all of as much world time: a little over half of it.

At as much world time, checkpoint by checkpoint (the life not slowed is the mean of its two runs):

| At as much world time, checkpoint by checkpoint: the food (the exam) | held in most dreams for, ticks, CS4x | held in most dreams for, ticks, CS4Lx | held in most dreams for, ticks, CS not slowed (the mean of its two runs) | held at dreamed tick 8, CS4x | held at dreamed tick 8, CS4Lx | held at dreamed tick 8, CS not slowed (the mean of its two runs) | off its heading by, px a tick, CS4x | off its heading by, px a tick, CS4Lx | off its heading by, px a tick, CS not slowed (the mean of its two runs) |
|---|---|---|---|---|---|---|---|---|---|
| 10,000 (the slowed lives at 40,000) | 3 | 4 | 6.0 | .125 | .152 | .316 | .577 | .468 | .264 |
| 20,000 (the slowed lives at 80,000) | 5 | 8 | 7.0 | .248 | .521 | .436 | .368 | .234 | .291 |
| 30,000 (the slowed lives at 120,000) | 5 | 6 | 10.0 | .258 | .373 | .648 | .437 | .323 | .176 |
| 40,000 (the slowed lives at 160,000) | 4 | 8 | 6.0 | .158 | .539 | .348 | .489 | .205 | .326 |
| 50,000 (the slowed lives at 200,000) | 6 | 8 | 8.0 | .340 | .557 | .566 | .344 | .209 | .240 |
| 60,000 (the slowed lives at 240,000) | 6 | 10 | 9.5 | .350 | .637 | .641 | .329 | .170 | .201 |

| At as much world time, checkpoint by checkpoint: the poison (the exam) | held in most dreams for, ticks, CS4x | held in most dreams for, ticks, CS4Lx | held in most dreams for, ticks, CS not slowed (the mean of its two runs) | held at dreamed tick 8, CS4x | held at dreamed tick 8, CS4Lx | held at dreamed tick 8, CS not slowed (the mean of its two runs) | off its heading by, px a tick, CS4x | off its heading by, px a tick, CS4Lx | off its heading by, px a tick, CS not slowed (the mean of its two runs) |
|---|---|---|---|---|---|---|---|---|---|
| 10,000 (the slowed lives at 40,000) | 3 | 4 | 6.5 | .055 | .148 | .418 | .188 | .218 | .157 |
| 20,000 (the slowed lives at 80,000) | 4 | 6 | 6.5 | .154 | .389 | .410 | .337 | .212 | .241 |
| 30,000 (the slowed lives at 120,000) | 3 | 7 | 9.5 | .121 | .465 | .646 | .369 | .208 | .166 |
| 40,000 (the slowed lives at 160,000) | 4 | 9 | 6.0 | .160 | .588 | .379 | .275 | .182 | .239 |
| 50,000 (the slowed lives at 200,000) | 4 | 5 | 12.0 | .150 | .340 | .748 | .218 | .176 | .154 |
| 60,000 (the slowed lives at 240,000) | 4 | 8 | 10.5 | .145 | .576 | .716 | .291 | .192 | .158 |

- From 20,000 ticks of world time on, the window of 32 holds the food for 8, 6, 8, 8 and 10 ticks where the life not slowed holds it for 7.0, 10.0, 6.0, 8.0 and 9.5. The swings of the two worlds do not fall at the same world time.
- At the last tick: the food held for 10 ticks (the window of 32), 6 (the window of 8), and 9 and 10 (the two runs not slowed); the poison for 8, 4, and 11 and 10.

| The long lives at their last tick beside the life not slowed at its last (the exam) | CS4x at 60,000 ticks | CS4x at 240,000 ticks | CS4Lx at 60,000 ticks | CS4Lx at 240,000 ticks | CS not slowed at 60,000 ticks | CS not slowed, its second run, at 60,000 ticks |
|---|---|---|---|---|---|---|
| One tick of the world not slowed ahead: skill against copy | .300 | .286 | .442 | .405 | .257 | .261 |
| The food held in most dreams for, ticks | 4 | 6 | 5 | 10 | 9 | 10 |
| The food held at dreamed tick 8, every disc | .223 | .350 | .311 | .637 | .613 | .668 |
| The food on its course: share of the true way gone | .780 | .847 | .842 | .964 | .939 | .951 |
| The food on its course: off its heading by, px a tick (rms) | .483 | .329 | .401 | .170 | .218 | .185 |
| The poison held in most dreams for, ticks | 4 | 4 | 6 | 8 | 11 | 10 |
| The poison held at dreamed tick 8, every disc | .217 | .145 | .338 | .576 | .725 | .707 |
| The poison on its course: share of the true way gone | .566 | .382 | .760 | .866 | .888 | .887 |
| The poison on its course: off its heading by, px a tick (rms) | .340 | .291 | .284 | .192 | .156 | .160 |
| Bright pixels of a frame at dreamed tick 16 | 842 | 798 | 807 | 808 | 804 | 806 |
| The ruler's food on its course: off its heading by, px a tick | .077 | .077 | .077 | .077 | .078 | .078 |
| The ruler's poison on its course: off its heading by, px a tick | .093 | .093 | .093 | .093 | .098 | .098 |

The two long lives against each other from 70,000 ticks on:

| The long life with the window of 32 against the one with the window of 8, at the 18 checkpoints from 70,000 ticks on (the exam) | of 18 |
|---|---|
| The food held at dreamed tick 8: the window of 32 above | 17 |
| The food nearer its heading: the window of 32 | 17 |
| The food held for more ticks: the window of 32 | 15 |
| The food held for as many ticks | 3 |
| The poison held for more ticks: the window of 32 | 18 |

Every checkpoint of the two long lives:

| CS4x by its ticks: the food (the exam) | held in most dreams for, ticks | held at dreamed tick 8 | share of the true way gone | off its heading by, px a tick | heading off by, degrees |
|---|---|---|---|---|---|
| 10,000 (2,500 of world time) | 1 | .029 | .696 | .913 | 44.7 |
| 20,000 (5,000 of world time) | 2 | .047 | .450 | .565 | 51.1 |
| 30,000 (7,500 of world time) | 3 | .088 | .639 | .590 | 35.2 |
| 40,000 (10,000 of world time) | 3 | .125 | .615 | .577 | 40.2 |
| 50,000 (12,500 of world time) | 4 | .203 | .835 | .471 | 22.7 |
| 60,000 (15,000 of world time) | 4 | .223 | .780 | .483 | 27.1 |
| 70,000 (17,500 of world time) | 5 | .242 | .829 | .450 | 22.4 |
| 80,000 (20,000 of world time) | 5 | .248 | .848 | .368 | 17.8 |
| 90,000 (22,500 of world time) | 7 | .443 | .931 | .309 | 14.2 |
| 100,000 (25,000 of world time) | 7 | .404 | .901 | .289 | 13.2 |
| 110,000 (27,500 of world time) | 4 | .199 | .758 | .467 | 31.9 |
| 120,000 (30,000 of world time) | 5 | .258 | .865 | .437 | 20.9 |
| 130,000 (32,500 of world time) | 4 | .188 | .781 | .438 | 26.3 |
| 140,000 (35,000 of world time) | 6 | .279 | .895 | .354 | 17.3 |
| 150,000 (37,500 of world time) | 7 | .428 | .844 | .283 | 15.7 |
| 160,000 (40,000 of world time) | 4 | .158 | .705 | .489 | 31.7 |
| 170,000 (42,500 of world time) | 6 | .367 | .837 | .280 | 15.5 |
| 180,000 (45,000 of world time) | 6 | .352 | .814 | .290 | 17.1 |
| 190,000 (47,500 of world time) | 4 | .199 | .755 | .388 | 25.4 |
| 200,000 (50,000 of world time) | 6 | .340 | .818 | .344 | 22.2 |
| 210,000 (52,500 of world time) | 5 | .289 | .829 | .364 | 20.8 |
| 220,000 (55,000 of world time) | 4 | .141 | .748 | .457 | 25.4 |
| 230,000 (57,500 of world time) | 5 | .225 | .811 | .427 | 25.1 |
| 240,000 (60,000 of world time) | 6 | .350 | .847 | .329 | 17.6 |

| CS4Lx by its ticks: the food (the exam) | held in most dreams for, ticks | held at dreamed tick 8 | share of the true way gone | off its heading by, px a tick | heading off by, degrees |
|---|---|---|---|---|---|
| 10,000 (2,500 of world time) | 1 | .037 | .656 | .879 | 54.3 |
| 20,000 (5,000 of world time) | 2 | .049 | .256 | .280 | 49.4 |
| 30,000 (7,500 of world time) | 3 | .096 | .577 | .553 | 35.9 |
| 40,000 (10,000 of world time) | 4 | .152 | .771 | .468 | 24.4 |
| 50,000 (12,500 of world time) | 6 | .404 | .872 | .270 | 13.3 |
| 60,000 (15,000 of world time) | 5 | .311 | .842 | .401 | 20.5 |
| 70,000 (17,500 of world time) | 5 | .332 | .836 | .428 | 21.9 |
| 80,000 (20,000 of world time) | 8 | .521 | .922 | .234 | 10.2 |
| 90,000 (22,500 of world time) | 8 | .561 | .951 | .223 | 9.3 |
| 100,000 (25,000 of world time) | 7 | .422 | .914 | .274 | 12.3 |
| 110,000 (27,500 of world time) | 4 | .189 | .819 | .504 | 27.1 |
| 120,000 (30,000 of world time) | 6 | .373 | .926 | .323 | 13.4 |
| 130,000 (32,500 of world time) | 8 | .516 | .932 | .225 | 9.9 |
| 140,000 (35,000 of world time) | 8 | .568 | .973 | .221 | 9.5 |
| 150,000 (37,500 of world time) | 10 | .676 | .938 | .174 | 7.9 |
| 160,000 (40,000 of world time) | 8 | .539 | .912 | .205 | 9.2 |
| 170,000 (42,500 of world time) | 8 | .570 | .947 | .215 | 10.3 |
| 180,000 (45,000 of world time) | 9 | .613 | .921 | .185 | 8.4 |
| 190,000 (47,500 of world time) | 7 | .484 | .954 | .253 | 10.5 |
| 200,000 (50,000 of world time) | 8 | .557 | .973 | .209 | 9.7 |
| 210,000 (52,500 of world time) | 9 | .590 | .973 | .202 | 8.4 |
| 220,000 (55,000 of world time) | 8 | .533 | .930 | .210 | 8.8 |
| 230,000 (57,500 of world time) | 7 | .436 | .934 | .279 | 13.2 |
| 240,000 (60,000 of world time) | 10 | .637 | .964 | .170 | 7.8 |

| CS4x by its ticks: the poison (the exam) | held in most dreams for, ticks | held at dreamed tick 8 | share of the true way gone | off its heading by, px a tick | heading off by, degrees |
|---|---|---|---|---|---|
| 10,000 (2,500 of world time) | 2 | .061 | .215 | .441 | 94.5 |
| 20,000 (5,000 of world time) | 3 | .031 | .159 | .142 | 74.2 |
| 30,000 (7,500 of world time) | 3 | .090 | .267 | .252 | 67.1 |
| 40,000 (10,000 of world time) | 3 | .055 | .239 | .188 | 63.1 |
| 50,000 (12,500 of world time) | 3 | .064 | .247 | .220 | 68.3 |
| 60,000 (15,000 of world time) | 4 | .217 | .566 | .340 | 52.0 |
| 70,000 (17,500 of world time) | 3 | .053 | .216 | .223 | 67.0 |
| 80,000 (20,000 of world time) | 4 | .154 | .459 | .337 | 66.7 |
| 90,000 (22,500 of world time) | 4 | .146 | .435 | .215 | 43.4 |
| 100,000 (25,000 of world time) | 3 | .102 | .324 | .223 | 57.1 |
| 110,000 (27,500 of world time) | 3 | .082 | .251 | .259 | 75.1 |
| 120,000 (30,000 of world time) | 3 | .121 | .363 | .369 | 69.5 |
| 130,000 (32,500 of world time) | 3 | .115 | .356 | .347 | 70.1 |
| 140,000 (35,000 of world time) | 4 | .172 | .473 | .317 | 55.2 |
| 150,000 (37,500 of world time) | 4 | .121 | .320 | .251 | 64.4 |
| 160,000 (40,000 of world time) | 4 | .160 | .446 | .275 | 58.9 |
| 170,000 (42,500 of world time) | 4 | .168 | .390 | .253 | 60.6 |
| 180,000 (45,000 of world time) | 4 | .164 | .407 | .218 | 48.1 |
| 190,000 (47,500 of world time) | 4 | .170 | .417 | .275 | 59.1 |
| 200,000 (50,000 of world time) | 4 | .150 | .385 | .218 | 56.4 |
| 210,000 (52,500 of world time) | 3 | .152 | .409 | .420 | 73.0 |
| 220,000 (55,000 of world time) | 3 | .137 | .294 | .404 | 88.3 |
| 230,000 (57,500 of world time) | 3 | .125 | .266 | .307 | 73.4 |
| 240,000 (60,000 of world time) | 4 | .145 | .382 | .291 | 58.0 |

| CS4Lx by its ticks: the poison (the exam) | held in most dreams for, ticks | held at dreamed tick 8 | share of the true way gone | off its heading by, px a tick | heading off by, degrees |
|---|---|---|---|---|---|
| 10,000 (2,500 of world time) | 2 | .053 | .189 | .286 | 92.3 |
| 20,000 (5,000 of world time) | 2 | .016 | .095 | .105 | 85.6 |
| 30,000 (7,500 of world time) | 3 | .092 | .298 | .273 | 76.0 |
| 40,000 (10,000 of world time) | 4 | .148 | .421 | .218 | 45.4 |
| 50,000 (12,500 of world time) | 4 | .172 | .424 | .187 | 41.6 |
| 60,000 (15,000 of world time) | 6 | .338 | .760 | .284 | 35.8 |
| 70,000 (17,500 of world time) | 5 | .215 | .517 | .170 | 35.3 |
| 80,000 (20,000 of world time) | 6 | .389 | .768 | .212 | 28.1 |
| 90,000 (22,500 of world time) | 7 | .414 | .726 | .184 | 22.6 |
| 100,000 (25,000 of world time) | 6 | .338 | .670 | .192 | 24.6 |
| 110,000 (27,500 of world time) | 5 | .268 | .678 | .246 | 29.1 |
| 120,000 (30,000 of world time) | 7 | .465 | .769 | .208 | 23.8 |
| 130,000 (32,500 of world time) | 7 | .428 | .750 | .197 | 25.8 |
| 140,000 (35,000 of world time) | 8 | .566 | .836 | .177 | 16.5 |
| 150,000 (37,500 of world time) | 7 | .492 | .748 | .184 | 20.7 |
| 160,000 (40,000 of world time) | 9 | .588 | .854 | .182 | 20.4 |
| 170,000 (42,500 of world time) | 9 | .574 | .806 | .184 | 18.6 |
| 180,000 (45,000 of world time) | 9 | .627 | .837 | .159 | 17.8 |
| 190,000 (47,500 of world time) | 7 | .447 | .723 | .188 | 30.9 |
| 200,000 (50,000 of world time) | 5 | .340 | .601 | .176 | 32.9 |
| 210,000 (52,500 of world time) | 7 | .451 | .825 | .230 | 23.3 |
| 220,000 (55,000 of world time) | 6 | .387 | .791 | .231 | 25.4 |
| 230,000 (57,500 of world time) | 6 | .365 | .718 | .225 | 28.5 |
| 240,000 (60,000 of world time) | 8 | .576 | .866 | .192 | 18.9 |

### 5. Does it level off

As the plan reads it (three checkpoints 20,000 ticks apart against the three before; the yardstick is the largest difference between three runs at 60,000 ticks):

| Does it level off, as the plan reads it: the mean of the checkpoints at 200,000, 220,000 and 240,000 ticks against 140,000, 160,000 and 180,000 (the exam) | 140,000 to 180,000 ticks | 200,000 to 240,000 ticks | the change | the largest difference between three runs at 60,000 ticks | the change is larger than that |
|---|---|---|---|---|---|
| CS4x: the food held in most dreams for, ticks | 5.33 | 5.33 | 0.00 | 0 | no |
| CS4x: the food held at dreamed tick 8, every disc | .263 | .277 | .014 | .037 | no |
| CS4x: the food on its course: share of the true way gone | .805 | .804 | .000 | .038 | no |
| CS4x: the food on its course: off its heading by, px a tick (rms) | .377 | .377 | −.001 | .056 | no |
| CS4x: the food on its course: its heading off by, degrees (rms) | 22.0 | 21.7 | −0.3 | 5.3 | no |
| CS4x: the poison held in most dreams for, ticks | 4.00 | 3.67 | −0.33 | 0 | yes |
| CS4x: the poison held at dreamed tick 8, every disc | .165 | .144 | −.021 | .072 | no |
| CS4x: the poison on its course: share of the true way gone | .442 | .354 | −.088 | .103 | no |
| CS4x: the poison on its course: off its heading by, px a tick (rms) | .270 | .305 | .035 | .059 | no |
| CS4x: the poison on its course: its heading off by, degrees (rms) | 54.1 | 67.6 | 13.5 | 2.5 | yes |
| CS4x: one tick of the world not slowed ahead: skill against copy | .294 | .276 | −.019 | .033 | no |
| CS4Lx: the food held in most dreams for, ticks | 8.33 | 8.67 | 0.33 | 1 | no |
| CS4Lx: the food held at dreamed tick 8, every disc | .574 | .576 | .002 | .074 | no |
| CS4Lx: the food on its course: share of the true way gone | .935 | .956 | .020 | .082 | no |
| CS4Lx: the food on its course: off its heading by, px a tick (rms) | .203 | .196 | −.007 | .062 | no |
| CS4Lx: the food on its course: its heading off by, degrees (rms) | 9.1 | 8.8 | −0.3 | 7.6 | no |
| CS4Lx: the poison held in most dreams for, ticks | 8.67 | 6.33 | −2.33 | 0 | yes |
| CS4Lx: the poison held at dreamed tick 8, every disc | .594 | .434 | −.160 | .059 | yes |
| CS4Lx: the poison on its course: share of the true way gone | .842 | .753 | −.090 | .086 | yes |
| CS4Lx: the poison on its course: off its heading by, px a tick (rms) | .173 | .199 | .027 | .019 | yes |
| CS4Lx: the poison on its course: its heading off by, degrees (rms) | 18.2 | 25.7 | 7.5 | 4.8 | yes |
| CS4Lx: one tick of the world not slowed ahead: skill against copy | .434 | .398 | −.035 | .051 | no |

With every checkpoint (six against six):

| Does it level off, every checkpoint: the mean of the six at 190,000 to 240,000 ticks against the six at 130,000 to 180,000 (the exam) | 130,000 to 180,000 ticks | 190,000 to 240,000 ticks | the change | one checkpoint's spread over the twelve (standard deviation) | the change's standard error by each six's own spread |
|---|---|---|---|---|---|
| CS4x: the food held in most dreams for, ticks | 5.50 | 5.00 | −0.50 | 1.06 | 0.62 |
| CS4x: the food held at dreamed tick 8, every disc | .295 | .257 | −.038 | .093 | .055 |
| CS4x: the food on its course: share of the true way gone | .813 | .801 | −.011 | .052 | .031 |
| CS4x: the food on its course: off its heading by, px a tick (rms) | .355 | .385 | .029 | .070 | .042 |
| CS4x: the food on its course: its heading off by, degrees (rms) | 20.6 | 22.7 | 2.2 | 5.15 | 3.04 |
| CS4x: the poison held in most dreams for, ticks | 3.83 | 3.50 | −0.33 | 0.49 | 0.28 |
| CS4x: the poison held at dreamed tick 8, every disc | .150 | .146 | −.004 | .020 | .012 |
| CS4x: the poison on its course: share of the true way gone | .399 | .359 | −.040 | .061 | .035 |
| CS4x: the poison on its course: off its heading by, px a tick (rms) | .277 | .319 | .043 | .066 | .037 |
| CS4x: the poison on its course: its heading off by, degrees (rms) | 59.6 | 68.0 | 8.5 | 10.79 | 5.96 |
| CS4x: one tick of the world not slowed ahead: skill against copy | .297 | .286 | −.011 | .030 | .018 |
| CS4Lx: the food held in most dreams for, ticks | 8.50 | 8.17 | −0.33 | 0.98 | 0.59 |
| CS4Lx: the food held at dreamed tick 8, every disc | .580 | .539 | −.041 | .066 | .038 |
| CS4Lx: the food on its course: share of the true way gone | .937 | .954 | .017 | .021 | .012 |
| CS4Lx: the food on its course: off its heading by, px a tick (rms) | .204 | .220 | .016 | .031 | .018 |
| CS4Lx: the food on its course: its heading off by, degrees (rms) | 9.2 | 9.7 | 0.5 | 1.47 | 0.88 |
| CS4Lx: the poison held in most dreams for, ticks | 8.17 | 6.50 | −1.67 | 1.30 | 0.59 |
| CS4Lx: the poison held at dreamed tick 8, every disc | .546 | .428 | −.118 | .098 | .046 |
| CS4Lx: the poison on its course: share of the true way gone | .805 | .754 | −.051 | .076 | .043 |
| CS4Lx: the poison on its course: off its heading by, px a tick (rms) | .180 | .207 | .026 | .023 | .011 |
| CS4Lx: the poison on its course: its heading off by, degrees (rms) | 20.0 | 26.6 | 6.7 | 5.40 | 2.50 |
| CS4Lx: one tick of the world not slowed ahead: skill against copy | .425 | .408 | −.017 | .022 | .013 |

- **The window of 8 has levelled off:** the food held for 5.33 ticks at 140,000 to 180,000 and 5.33 at 200,000 to 240,000, its heading off by .377 and .377 px a tick, .805 and .804 of its way. Over six checkpoints against six: 5.50 and 5.00 ticks.
- **The window of 32 has levelled off for the food:** 8.33 and 8.67 ticks, .203 and .196 px a tick, .935 and .956 of its way.
- **The poison with the window of 32 fell in the last quarter:** by the plan's reading 8.67 ticks to 6.33, at tick 8 in .594 of the dreams to .434. The plan's yardstick (what three runs differ by) is not the uncertainty of a checkpoint (section 3). Over six checkpoints against six it is 8.17 to 6.50 ticks, a change of 1.67 with a standard error of .59 by the checkpoints' own spread. The life not slowed has swings of that size (its poison held for 6 to 12 ticks). I cannot say whether this fall is one.

### 6. For every tick a dream rolls

vm-00141's reason for the broken dream was that a rolled tick loses as much in a slowed world as before, so that the same distance costs 4 times the loss. This is section 4's pace and heading put per rolled tick, not another result:

| For every tick a dream rolls (the exam's discs on their course; the steady error of the first 8 dreamed ticks, divided by the world ticks in one; the mean of the checkpoints) | CS4x, 10,000 to 60,000 ticks | CS4x, 190,000 to 240,000 ticks | CS4Lx, 10,000 to 60,000 ticks | CS4Lx, 190,000 to 240,000 ticks | CS not slowed, 10,000 to 60,000 ticks, both runs |
|---|---|---|---|---|---|
| The food moves, px a world tick | .375 | .375 | .375 | .375 | 1.500 |
| The dreamed food falls behind by, px a rolled tick | .124 | .075 | .127 | .017 | .124 |
| The dreamed food goes to the side by, px a rolled tick (rms) | .150 | .096 | .119 | .055 | .250 |
| The poison moves, px a world tick | .187 | .187 | .187 | .187 | .750 |
| The dreamed poison falls behind by, px a rolled tick | .135 | .120 | .119 | .046 | .146 |
| The dreamed poison goes to the side by, px a rolled tick (rms) | .066 | .080 | .056 | .052 | .186 |

- **In the first 60,000 ticks vm-00141's sentence holds:** the slowed lives' dreamed food falls behind by .124 and .127 px a rolled tick, as the life not slowed (.124), and goes to the side by .150 and .119 (.250).
- **Later, with the window of 32, it does not:** .017 px behind and .055 to the side a rolled tick in the last quarter, a seventh and a fifth of the life not slowed. Over a tick of the world not slowed (4 rolled ticks) that is .068 behind and .220 to the side, against .124 and .250.
- **With the window of 8 the loss a rolled tick falls less:** .075 behind and .096 to the side: over 4 rolled ticks .298 and .385.

### 7. The drift that the dreamed discs of a kind share

Found on the way, when the checkpoints swung (section 3); counted on the scored files, no life.

**The count** (`common142.py`). The drift part keeps, for every disc of the exam, how far the dreamed disc is from its true place at each dreamed tick, in the picture's x and y. For every disc on its course through dreamed tick 8, the straight line through those shifts is its velocity error w, in px a dreamed tick (as the part's own heading and pace). Over the discs of one kind at one checkpoint: w = b + a v + rest, where v is the disc's true velocity, a its pace error, and b one vector for all the discs of that kind: **the drift they share**. The exam's discs head every way (the mean of their unit headings is at most .11 long), so b is not the lag in another form. "With the drift taken off" is the heading error of w − b.

| The same fit on the rulers, which learn nothing (the exam; px a dreamed tick) | the food's shared drift, its size | the food off its heading by | with the drift taken off | the poison's shared drift, its size | the poison off its heading by | with the drift taken off |
|---|---|---|---|---|---|---|
| the world not slowed, a ruler through the last 2 recorded frames | .007 | .078 | .078 | .003 | .098 | .098 |
| the world not slowed, a ruler through the last 4 | .028 | .222 | .222 | .004 | .079 | .079 |
| the world not slowed, the last real frame held still | .001 | .009 | .009 | .000 | .011 | .011 |
| the world not slowed: the mean heading of the exam's discs on their course (a unit vector each; x, y) | −0.09, −0.06 |  |  | 0.00, −0.01 |  |  |
| the world slowed 4 times, a ruler through the last 2 recorded frames | .007 | .077 | .077 | .009 | .093 | .093 |
| the world slowed 4 times, a ruler through the last 4 | .004 | .183 | .183 | .004 | .072 | .072 |
| the world slowed 4 times, the last real frame held still | .001 | .009 | .009 | .000 | .011 | .011 |
| the world slowed 4 times: the mean heading of the exam's discs on their course (a unit vector each; x, y) | −0.07, 0.03 |  |  | −0.05, 0.00 |  |  |

- **A ruler has no such drift** (.009 px a tick and less for the ruler through 2 frames), so the fit does not make one up. By the median of the discs the drift is the same vector as by least squares (the cosine between the two .96 to 1.00 for the CNN's lives), and one coordinate of it has a standard error of .008 to .023 px a tick.

| Within a kind the drift is in every world of the exam: at the checkpoints where the shared drift is .1 px a tick or more, the exam's worlds (16) whose own discs' mean error points along it | checkpoints with a drift of .1 px a tick or more | worlds whose discs go along it, of the worlds at those checkpoints | the fewest at one checkpoint, of 16 |
|---|---|---|---|
| CS4x, the food | 21 | 335 of 336 | 15 |
| CS4x, the poison | 21 | 334 of 336 | 15 |
| CS4Lx, the food | 17 | 272 of 272 | 16 |
| CS4Lx, the poison | 13 | 208 of 208 | 16 |
| CS, the food | 4 | 64 of 64 | 16 |
| CS, the poison | 2 | 32 of 32 | 16 |
| YCS, the food | 4 | 63 of 64 | 15 |
| YCS, the poison | 2 | 32 of 32 | 16 |

- **It is in every world of the exam.** At the checkpoints where the food's drift is .1 px a tick or more, the mean error of a world's own food discs points along it in 335 of 336 and 272 of 272 worlds for the two long lives, and in 64 of 64 and 63 of 64 for the two runs not slowed.

| The food's shared drift against the poison's at the same checkpoint | the correlation over the checkpoints (x and y pooled) | the two point the same way (a cosine above 0) |
|---|---|---|
| CS4x | 0.27 | 16 of 24 |
| CS4Lx | −0.01 | 10 of 24 |
| CS | −0.20 | 2 of 6 |
| YCS | 0.21 | 4 of 6 |

- **The food's and the poison's are different vectors.** Over the checkpoints they correlate .27 and −.01 in the two long lives and −.20 and .21 in the two runs not slowed. It is a drift of the discs of one kind, not of the frame.

| The shared drift over the checkpoints of a life (the exam; px a dreamed tick, root mean square over the checkpoints) | the food's shared drift, its size | the food off its heading by | with the drift taken off | the drift's share of the heading's squared error | the poison's shared drift, its size | the poison off its heading by | with the drift taken off | the drift's share of the heading's squared error |
|---|---|---|---|---|---|---|---|---|
| CS not slowed, 10,000 to 60,000 ticks | .141 | .250 | .205 | 0.33 | .109 | .187 | .164 | 0.23 |
| CS not slowed, its second run | .162 | .261 | .206 | 0.38 | .129 | .192 | .163 | 0.28 |
| CS4 (vm-00141), 10,000 to 60,000 ticks | .597 | .643 | .369 | 0.67 | .249 | .286 | .222 | 0.40 |
| YCS4, 10,000 to 60,000 | .608 | .657 | .373 | 0.68 | .256 | .283 | .214 | 0.43 |
| CS4x, 10,000 to 60,000 | .552 | .618 | .364 | 0.65 | .265 | .282 | .208 | 0.46 |
| CS4x, 70,000 to 240,000 | .262 | .382 | .298 | 0.39 | .252 | .296 | .231 | 0.39 |
| CS4x, 190,000 to 240,000 | .261 | .387 | .302 | 0.39 | .309 | .327 | .235 | 0.49 |
| CS4L (vm-00141), 10,000 to 60,000 ticks | .489 | .537 | .342 | 0.59 | .247 | .257 | .189 | 0.46 |
| YCS4L, 10,000 to 60,000 | .478 | .521 | .318 | 0.63 | .245 | .240 | .169 | 0.50 |
| CS4Lx, 10,000 to 60,000 | .496 | .518 | .295 | 0.68 | .234 | .235 | .173 | 0.46 |
| CS4Lx, 70,000 to 240,000 | .174 | .266 | .208 | 0.39 | .129 | .198 | .170 | 0.26 |
| CS4Lx, 190,000 to 240,000 | .139 | .223 | .175 | 0.39 | .147 | .208 | .166 | 0.36 |
| OD4, the transformer slowed 4 times (vm-00141), 20,000 to 60,000 | .103 | .420 | .414 | 0.03 | .020 | .150 | .150 | 0.00 |
| OD4L, the transformer with a window of 32 (vm-00141), 20,000 to 60,000 | .089 | .422 | .417 | 0.02 | .026 | .192 | .191 | 0.01 |
| OD, the transformer not slowed (vm-00120), 20,000 to 60,000 (4 checkpoints) | .195 | .438 | .409 | 0.13 | .064 | .296 | .293 | 0.02 |
| P16, the transformer with a window of 16 ticks, not slowed (vm-00139), 20,000 to 60,000 (4 checkpoints) | .143 | .346 | .317 | 0.16 | .058 | .255 | .250 | 0.03 |
| OD, seed 2, not slowed, 20,000 to 60,000 (4 checkpoints) | .183 | .477 | .446 | 0.12 | .085 | .288 | .282 | 0.04 |
| P16, seed 2, not slowed, 20,000 to 60,000 (4 checkpoints) | .107 | .458 | .447 | 0.05 | .089 | .296 | .291 | 0.03 |

- **In the life not slowed** the food's shared drift is .141 and .162 px a tick (root mean square over six checkpoints, the two runs): .33 and .38 of the heading's squared error. With it taken off the heading is off by .205 and .206 px a tick, not .250 and .261.
- **In the slowed lives' first 60,000 ticks it is far larger:** .552 to .608 px a tick with the window of 8 and .478 to .496 with the window of 32, .59 to .68 of the heading's squared error in the six lives.
- **Later it is smaller and still a part:** from 70,000 ticks on .262 px a tick with the window of 8 and .174 with the window of 32, .39 of the squared error in both. In the last quarter the window of 32 has .139, as the life not slowed.
- **It is not why the window of 8 falls short.** With the drift taken off, the food's heading from 70,000 ticks on is off by .298 px a tick with the window of 8 and by .208 with the window of 32 (the life not slowed .205).
- **One vector fits the heading a little short** (found by the independent reader): a vector fitted to the heading's error alone takes it to .195, .288 and .200 px a tick where the shared drift takes it to .205, .298 and .208. The order is the same.

| One vector fitted to the heading's error alone (the food; px a dreamed tick, root mean square over the checkpoints) | off its heading by | with the shared drift taken off (fitted to the whole error) | with a vector fitted to the heading's error alone taken off |
|---|---|---|---|
| CS not slowed, 10,000 to 60,000 ticks | .250 | .205 | .195 |
| CS4x, 70,000 to 240,000 ticks | .382 | .298 | .288 |
| CS4Lx, 70,000 to 240,000 ticks | .266 | .208 | .200 |

**The drift belongs to the moment, not to the run or the net.**

| The drift that the exam's dreamed food discs share, the life not slowed, its two runs (px a dreamed tick) | CS: the drift (x, y) | YCS: the drift (x, y) | CS: its size | YCS: its size | the cosine between the two | CS: off its heading by | CS: with the drift taken off | YCS: off its heading by | YCS: with the drift taken off |
|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0.10, −0.14 | 0.19, −0.15 | .169 | .247 | 0.96 | .250 | .194 | .278 | .176 |
| 20,000 | −0.11, 0.03 | −0.18, 0.10 | .115 | .206 | 0.96 | .254 | .210 | .328 | .231 |
| 30,000 | 0.05, 0.03 | 0.04, 0.00 | .058 | .041 | 0.80 | .181 | .172 | .171 | .168 |
| 40,000 | −0.08, 0.19 | −0.12, 0.13 | .203 | .181 | 0.95 | .325 | .247 | .327 | .260 |
| 50,000 | 0.00, 0.16 | 0.01, 0.12 | .157 | .125 | 1.00 | .248 | .200 | .233 | .205 |
| 60,000 | −0.07, −0.05 | −0.02, −0.05 | .088 | .056 | 0.85 | .218 | .199 | .185 | .180 |

| The drift that the exam's dreamed food discs share, the window of 8 ticks, its first and second run (px a dreamed tick) | CS4: the drift (x, y) | YCS4: the drift (x, y) | CS4: its size | YCS4: its size | the cosine between the two | CS4: off its heading by | CS4: with the drift taken off | YCS4: off its heading by | YCS4: with the drift taken off |
|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0.69, −0.50 | 0.60, −0.58 | .848 | .832 | 0.99 | .938 | .461 | .913 | .421 |
| 20,000 | −0.42, −0.33 | −0.64, −0.37 | .536 | .740 | 0.99 | .509 | .282 | .720 | .336 |
| 30,000 | 0.09, −0.64 | 0.08, −0.64 | .646 | .643 | 1.00 | .655 | .317 | .650 | .332 |
| 40,000 | 0.52, −0.51 | 0.38, −0.45 | .725 | .589 | 1.00 | .681 | .345 | .579 | .349 |
| 50,000 | 0.12, 0.22 | 0.10, 0.14 | .250 | .166 | 0.99 | .477 | .431 | .447 | .424 |
| 60,000 | −0.36, −0.05 | −0.44, −0.01 | .360 | .438 | 0.99 | .469 | .347 | .524 | .365 |

- Two runs of one life have nearly the same drift at the same tick: the cosine between the two vectors is .80 to 1.00 in the life not slowed and .99 to 1.00 in the slowed life with the window of 8 (.87 to 1.00 with the window of 32).
- **Two nets with different windows have it too.** The two long lives are different nets in the same world. Over their 24 checkpoints the cosine between their food drifts is above 0 at 21 and above .8 at 16 (the poison's: 22 and 16).

| The drift that the exam's dreamed food discs share, the two long lives slowed 4 times (px a dreamed tick) | CS4x: the drift (x, y) | CS4Lx: the drift (x, y) | CS4x: its size | CS4Lx: its size | the cosine between the two | CS4x: off its heading by | CS4x: with the drift taken off | CS4Lx: off its heading by | CS4Lx: with the drift taken off |
|---|---|---|---|---|---|---|---|---|---|
| 10,000 | 0.60, −0.56 | 0.75, −0.47 | .820 | .890 | 0.98 | .913 | .426 | .879 | .373 |
| 20,000 | −0.54, −0.27 | −0.28, −0.04 | .606 | .281 | 0.95 | .565 | .281 | .280 | .197 |
| 30,000 | −0.02, −0.53 | −0.05, −0.57 | .527 | .573 | 1.00 | .590 | .353 | .553 | .298 |
| 40,000 | 0.33, −0.46 | 0.11, −0.42 | .566 | .436 | 0.93 | .577 | .343 | .468 | .293 |
| 50,000 | 0.14, 0.16 | 0.01, 0.06 | .217 | .059 | 0.85 | .471 | .422 | .270 | .268 |
| 60,000 | −0.36, −0.12 | −0.28, 0.00 | .382 | .285 | 0.95 | .483 | .336 | .401 | .312 |
| 70,000 | −0.03, −0.09 | −0.18, −0.18 | .093 | .250 | 0.89 | .450 | .438 | .428 | .360 |
| 80,000 | −0.28, 0.08 | 0.05, 0.09 | .293 | .102 | −0.21 | .368 | .243 | .234 | .216 |
| 90,000 | 0.06, −0.08 | 0.03, 0.09 | .102 | .093 | −0.56 | .309 | .289 | .223 | .205 |
| 100,000 | 0.08, −0.11 | 0.13, −0.05 | .133 | .140 | 0.83 | .289 | .254 | .274 | .243 |
| 110,000 | −0.36, 0.16 | −0.44, −0.16 | .390 | .463 | 0.71 | .467 | .318 | .504 | .262 |
| 120,000 | 0.20, −0.20 | 0.16, −0.15 | .283 | .223 | 1.00 | .437 | .325 | .323 | .229 |
| 130,000 | −0.43, 0.05 | −0.15, −0.07 | .430 | .170 | 0.86 | .438 | .239 | .225 | .172 |
| 140,000 | −0.08, 0.24 | −0.10, −0.01 | .253 | .103 | 0.19 | .354 | .257 | .221 | .193 |
| 150,000 | −0.15, −0.02 | −0.01, 0.01 | .154 | .012 | 0.78 | .283 | .254 | .174 | .174 |
| 160,000 | −0.41, −0.12 | −0.08, −0.06 | .426 | .096 | 0.93 | .489 | .331 | .205 | .175 |
| 170,000 | 0.07, 0.05 | 0.07, −0.07 | .084 | .103 | 0.13 | .280 | .276 | .215 | .187 |
| 180,000 | −0.05, −0.11 | −0.03, −0.03 | .126 | .047 | 0.92 | .290 | .269 | .185 | .181 |
| 190,000 | −0.23, −0.05 | −0.18, 0.04 | .237 | .183 | 0.91 | .388 | .299 | .253 | .172 |
| 200,000 | −0.09, 0.02 | 0.00, −0.06 | .089 | .059 | −0.22 | .344 | .329 | .209 | .197 |
| 210,000 | 0.09, 0.24 | −0.01, 0.13 | .257 | .130 | 0.91 | .364 | .290 | .202 | .158 |
| 220,000 | −0.38, 0.01 | −0.16, 0.06 | .377 | .172 | 0.94 | .457 | .285 | .210 | .135 |
| 230,000 | 0.34, −0.02 | 0.16, −0.07 | .339 | .176 | 0.95 | .427 | .302 | .279 | .212 |
| 240,000 | −0.11, −0.10 | −0.04, 0.02 | .146 | .046 | 0.37 | .329 | .303 | .170 | .165 |

**The swing of a checkpoint is largely this drift's size.**

| The swing of a checkpoint and the size of its shared drift: the correlation over a life's checkpoints | the food's drift and the ticks the food is held | the food's drift and the food held at tick 8 | the poison's drift and the ticks the poison is held | the poison's drift and the poison held at tick 8 |
|---|---|---|---|---|
| CS not slowed, 6 checkpoints | −0.94 | −0.88 | −0.69 | −0.74 |
| its second run, 6 checkpoints | −0.97 | −0.96 | −0.89 | −0.89 |
| CS4x, the 18 checkpoints from 70,000 ticks | −0.79 | −0.82 | −0.66 | −0.15 |
| CS4Lx, the 18 checkpoints from 70,000 ticks | −0.90 | −0.93 | −0.46 | −0.47 |

- Over a life's checkpoints the ticks the food is held go against the size of the food's drift: a correlation of −.94 and −.97 in the two runs not slowed, −.79 and −.90 in the long lives from 70,000 ticks on.

**What the drift goes with.** The life's world is determined by its seed. Run again without its frames (`recent142.py`), it gives the velocity of the life's own discs at every tick. Over a life's checkpoints, the shared drift of the exam's dreamed food discs is set beside the mean velocity of the life's own two food discs over the last ticks before the checkpoint (x and y pooled; the same for the poison; the kinds crossed, and the same discs at another time, as controls):

![The shared drift against the life's own discs](images/shared_drift.png)

*Each point is one coordinate of one checkpoint of a long life: across, the mean velocity of the life's own discs just before the checkpoint; up, the drift that the exam's dreamed discs of that kind share.*

| The shared drift against the life's own discs, young and old: the correlation (the slope; the shuffles of the moments that give as much) | all 24 checkpoints | the first 6 (to 60,000 ticks) | the 18 from 70,000 ticks on | the 12 from 130,000 on | the part of the drift's squared size that the own discs' velocity accounts for (24 checkpoints) | the part of the drift's squared size that is in the first 6 checkpoints |
|---|---|---|---|---|---|---|
| CS4x: the food's drift against the life's own food discs, at the tick | 0.58 (0.20; 0 of 10,000) | 0.85 (0.44; 1 of 720) | 0.47 (0.12; 18 of 10,000) | 0.61 (0.16; 10 of 10,000) | 0.37 | 0.60 |
| CS4Lx: the food's drift against the life's own food discs, at the tick | 0.56 (0.15; 0 of 10,000) | 0.92 (0.41; 2 of 720) | 0.41 (0.07; 79 of 10,000) | 0.45 (0.05; 132 of 10,000) | 0.34 | 0.73 |
| CS4x: the poison's drift against the life's own poison discs, the last 10 ticks | 0.72 (0.36; 0 of 10,000) | 0.57 (0.33; 33 of 720) | 0.77 (0.36; 0 of 10,000) | 0.83 (0.48; 0 of 10,000) | 0.47 | 0.27 |
| CS4Lx: the poison's drift against the life's own poison discs, the last 10 ticks | 0.64 (0.20; 0 of 10,000) | 0.68 (0.37; 9 of 720) | 0.69 (0.16; 0 of 10,000) | 0.82 (0.22; 0 of 10,000) | 0.36 | 0.52 |

| The shared drift against the mean velocity of the life's own discs before the checkpoint, the world slowed 4 times, the long life with the window of 8 ticks (24 moments): the correlation over the checkpoints, x and y pooled (the slope) | the last tick | the last 10 ticks | the last 30 | the last 100 | the last 300 | the last 1,000 | of 10,000 shuffles of the moments, as large a correlation with the last tick | with the last 10 ticks |
|---|---|---|---|---|---|---|---|---|
| The food's shared drift against the life's own food discs | 0.58 (0.20) | 0.53 (0.19) | 0.41 (0.15) | 0.33 (0.13) | 0.08 (0.06) | −0.16 (−0.20) | 0 | 0 |
| The food's shared drift against the life's own poison discs | −0.21 (−0.17) | −0.11 (−0.09) | −0.10 (−0.07) | −0.12 (−0.08) | −0.13 (−0.15) | −0.02 (0.04) | 9255 | 7761 |
| The poison's shared drift against the life's own poison discs | 0.56 (0.23) | 0.72 (0.36) | 0.71 (0.35) | 0.53 (0.30) | 0.39 (0.30) | 0.16 (0.25) | 0 | 0 |
| The poison's shared drift against the life's own food discs | 0.20 (0.06) | 0.16 (0.05) | 0.10 (0.03) | 0.05 (0.02) | 0.04 (0.02) | 0.19 (0.18) | 926 | 1351 |

| The shared drift against the mean velocity of the life's own discs before the checkpoint, the world slowed 4 times, the long life with the window of 32 ticks (24 moments): the correlation over the checkpoints, x and y pooled (the slope) | the last tick | the last 10 ticks | the last 30 | the last 100 | the last 300 | the last 1,000 | of 10,000 shuffles of the moments, as large a correlation with the last tick | with the last 10 ticks |
|---|---|---|---|---|---|---|---|---|
| The food's shared drift against the life's own food discs | 0.56 (0.15) | 0.55 (0.16) | 0.42 (0.12) | 0.37 (0.12) | 0.20 (0.11) | −0.29 (−0.30) | 0 | 0 |
| The food's shared drift against the life's own poison discs | −0.23 (−0.14) | −0.18 (−0.11) | −0.20 (−0.12) | −0.19 (−0.11) | −0.20 (−0.18) | −0.08 (−0.05) | 9480 | 9001 |
| The poison's shared drift against the life's own poison discs | 0.45 (0.12) | 0.64 (0.20) | 0.62 (0.19) | 0.43 (0.15) | 0.32 (0.15) | 0.18 (0.17) | 6 | 0 |
| The poison's shared drift against the life's own food discs | 0.10 (0.02) | 0.03 (0.01) | −0.07 (−0.01) | −0.11 (−0.02) | −0.08 (−0.02) | 0.16 (0.09) | 2513 | 4094 |

| The same discs at another time: the correlation of the shared drift with the life's own discs' velocity that many ticks before or after the checkpoint (24 checkpoints) | 3,000 ticks before | 1,000 before | 300 before | at the checkpoint | 300 after | 1,000 after | 3,000 after |
|---|---|---|---|---|---|---|---|
| CS4x: the food's drift against the life's own food discs | 0.03 | −0.14 | −0.03 | 0.58 | −0.08 | −0.12 | −0.08 |
| CS4Lx: the food's drift against the life's own food discs | 0.08 | −0.10 | −0.09 | 0.56 | −0.19 | −0.07 | −0.13 |
| CS4x: the poison's drift against the life's own poison discs | −0.10 | 0.01 | 0.00 | 0.72 | 0.16 | −0.13 | −0.09 |
| CS4Lx: the poison's drift against the life's own poison discs | −0.23 | 0.03 | −0.05 | 0.64 | 0.08 | −0.28 | −0.24 |

- **In the slowed world a part of the drift goes the way the life's own discs of that kind are going.** The food's drift against the life's own food discs at the checkpoint's tick: a correlation of .58 and .56 over the 24 checkpoints of the two long lives (none of 10,000 shuffles of the moments gives as much). The poison's drift against the life's own poison discs over the last 10 ticks: .72 and .64 (none of 10,000).
- **For the food it is strong in the young life and weaker after.** In the first 60,000 ticks the correlation is .85 and .92 with a slope of .44 and .41 (the drift is four tenths of the own discs' mean velocity); over the 18 checkpoints from 70,000 on it is .47 and .41 with a slope of .12 and .07 (18 and 79 of 10,000 shuffles give as much). The first six checkpoints hold .60 and .73 of the drift's squared size. For the poison it holds late as well: .77 and .69 from 70,000 on.
- **It accounts for about a third of the drift:** .37 and .34 of the food's drift's squared size, .47 and .36 of the poison's. The rest of the drift goes with nothing I have counted.
- **It fades with the ticks before:** for the food .53 and .55 over the last 10 ticks, .41 and .42 over 30, .33 and .37 over 100, .08 and .20 over 300.
- **The controls:** the same discs' velocity 300 to 3,000 ticks before or after the checkpoint gives −.19 to .08 for the food and −.28 to .16 for the poison. The kinds crossed give −.21 and −.23 (the food's drift against the life's poison discs) and .20 and .10 (the poison's against its food discs); with 24 moments that is inside the noise, and in the six moments of the first 60,000 ticks the food's drift against the poison discs is −.59, the largest crossed value, so this control is a weak one. The food's and the poison's drifts being different vectors (above) says the same more firmly.
- **In the world not slowed the count does not show it for the food** (six moments, the two runs averaged): −.13 at the tick and −.53 over the last 30; the poison's .44 to .71 over the last 10 to 100 ticks (21 to 92 of the 720 orders of six moments give as much). There a food disc keeps its heading for about 15 ticks, in the world slowed 4 times for about 57.

| Six moments: the shared drift (the mean of the lives that share the moment) against the life's own discs: the correlation (of the 720 orders of the six moments, those that give as much) | at the tick | the last 10 ticks | the last 30 | the last 100 |
|---|---|---|---|---|
| slowed 4 times, the first 60,000 ticks: the mean of the six lives (three runs, two windows): the food's drift against the life's own food discs | 0.89 (1 of 720) | 0.80 (9 of 720) | 0.62 (24 of 720) | 0.51 (93 of 720) |
| slowed 4 times, the first 60,000 ticks: the mean of the six lives (three runs, two windows): the food's drift against the life's own poison discs | −0.59 (709 of 720) | −0.47 (712 of 720) | −0.47 (677 of 720) | −0.56 (676 of 720) |
| slowed 4 times, the first 60,000 ticks: the mean of the six lives (three runs, two windows): the poison's drift against the life's own poison discs | 0.07 (292 of 720) | 0.64 (25 of 720) | 0.56 (60 of 720) | 0.06 (288 of 720) |
| slowed 4 times, the first 60,000 ticks: the mean of the six lives (three runs, two windows): the poison's drift against the life's own food discs | −0.08 (410 of 720) | −0.31 (540 of 720) | −0.49 (684 of 720) | −0.49 (675 of 720) |
| not slowed: the mean of the two runs: the food's drift against the life's own food discs | −0.13 (379 of 720) | −0.38 (627 of 720) | −0.53 (683 of 720) | −0.13 (396 of 720) |
| not slowed: the mean of the two runs: the food's drift against the life's own poison discs | 0.11 (262 of 720) | 0.06 (235 of 720) | 0.18 (138 of 720) | 0.18 (221 of 720) |
| not slowed: the mean of the two runs: the poison's drift against the life's own poison discs | 0.07 (360 of 720) | 0.44 (92 of 720) | 0.66 (32 of 720) | 0.71 (21 of 720) |
| not slowed: the mean of the two runs: the poison's drift against the life's own food discs | −0.44 (624 of 720) | −0.57 (654 of 720) | −0.42 (670 of 720) | −0.41 (704 of 720) |

**The transformer.** Its update has memory in it (the newest window and 7 from memory). Its food drift, on the checkpoints at hand:

| The food's shared drift in px a tick, the transformer beside the CNN at the same ticks (root mean square over the checkpoints) | the drift's size, px a dreamed tick | its share of the heading's squared error |
|---|---|---|
| Not slowed: the transformer OD (vm-00120), seed 1 | .195 | 0.13 |
| Not slowed: the transformer P16 (vm-00139), seed 1 | .143 | 0.16 |
| Not slowed: the transformer OD, seed 2 | .183 | 0.12 |
| Not slowed: the transformer P16, seed 2 | .107 | 0.05 |
| Not slowed: the CNN (CS), seed 1, the same four ticks | .147 | 0.34 |
| Not slowed: the CNN, its second run | .153 | 0.35 |
| Slowed 4 times: the transformer OD4 (vm-00141), 20,000, 40,000 and 60,000 ticks | .103 | 0.03 |
| Slowed 4 times: the transformer OD4L, window 32 | .089 | 0.02 |
| Slowed 4 times: the CNN CS4 (vm-00141), the same three ticks | .560 | 0.66 |
| Slowed 4 times: the CNN CS4L, window 32 | .377 | 0.44 |

- **Slowed 4 times the transformer's food drift is small:** .103 and .089 px a tick, .03 and .02 of its squared heading error, where the CNN at the same ticks has .560 and .377 (.66 and .44).
- **In the world not slowed it is as large as the CNN's in px a tick:** .195, .143, .183 and .107 against .147 and .153. Its share is smaller (.05 to .16 against .34 and .35) because the rest of its heading error is larger (.346 to .477 px a tick).
- **My reading, not tested:** this CNN learns from the newest tick only, with no memory in its update. Its weights may come to hold the way the life's own things are moving just now, and when it dreams other things of that kind it carries them the same way; a slow world keeps a heading four times as long in ticks, which would give the weights more time to take it up. The transformer bears that out slowed 4 times and not in the world not slowed, and it differs from the CNN in more than its memory. Two thirds of the drift go with nothing counted here. A life of this CNN with memory in its update would test the reading.

### 8. The lives' own worlds

Each life on its own world after its end (64 starts), at its last tick: one checkpoint a life, which section 3 says is a sample.

| The lives' own worlds after their end (64 starts; a dreamed tick is a tick of the world not slowed) | CS4 (vm-00141), 60,000 ticks | YCS4, 60,000 ticks | CS4x, 240,000 ticks | CS4L (vm-00141), 60,000 ticks | YCS4L, 60,000 ticks | CS4Lx, 240,000 ticks | CS not slowed (vm-00140), 60,000 ticks | CS not slowed, its second run, 60,000 ticks |
|---|---|---|---|---|---|---|---|---|
| One tick of the world not slowed ahead: skill against copy | .714 | .741 | .801 | .762 | .779 | .867 | .837 | .834 |
| The food held in most dreams for, ticks | 5 | 4 | 7 | 4 | 5 | 10 | 9 | 10 |
| The food held at dreamed tick 8, every disc | .180 | .211 | .398 | .227 | .328 | .719 | .688 | .742 |
| The food on its course: share of the true way gone | .884 | .860 | .951 | .810 | .892 | .980 | .990 | 1.001 |
| The food on its course: off its heading by, px a tick (rms) | .443 | .527 | .267 | .455 | .391 | .120 | .150 | .114 |
| The poison held in most dreams for, ticks | 5 | 4 | 4 | 7 | 6 | 10 | 13 | 12 |
| The poison held at dreamed tick 8, every disc | .281 | .211 | .188 | .406 | .398 | .734 | .836 | .836 |
| The poison on its course: share of the true way gone | .663 | .592 | .500 | .780 | .687 | .892 | .952 | .950 |
| The poison on its course: off its heading by, px a tick (rms) | .415 | .356 | .278 | .304 | .248 | .175 | .124 | .137 |

- **The same order on the lives' own discs.** The long life with the window of 32 holds its own food for 10 ticks, its heading off by .120 px a tick, and its own poison for 10; the two runs not slowed their own food for 9 and 10 (.150 and .114) and their poison for 13 and 12. The long life with the window of 8: 7 ticks, .267, and 4.

### 9. The life itself, and what it cost

| The life's own next picture, one world tick ahead: skill against copy, by 20,000 ticks of the life | to 20,000 | to 40,000 | to 60,000 | to 80,000 | to 100,000 | to 120,000 | to 140,000 | to 160,000 | to 180,000 | to 200,000 | to 220,000 | to 240,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CS4x, the long life | .427 | .608 | .634 | .654 | .663 | .673 | .679 | .686 | .688 | .693 | .697 | .701 |
| CS4Lx, the long life | .402 | .655 | .691 | .715 | .727 | .739 | .745 | .754 | .759 | .762 | .770 | .774 |

- The picture of the next world tick goes on improving slowly to the end in both long lives (.634 to .701 from the third 20,000 ticks to the last with the window of 8, .691 to .774 with the window of 32), while the dream of the window of 8 has stood still since 70,000 ticks.

| The lives' logs | YCS4, its second run | YCS4L, its second run | CS4x, the long life | CS4Lx, the long life |
|---|---|---|---|---|
| Ticks a second over the life | 53.3 | 53.6 | 52.3 | 52.4 |
| Minutes | 18.7 | 18.6 | 76.5 | 76.3 |

- The four lives ran together on the RTX 4090 at 52 to 54 ticks a second each: a life of 240,000 ticks took 76 minutes with either window.

## Against the readings set before any life

- **The yardstick** (the largest difference between three runs at 60,000 ticks; section 1). Of vm-00141's differences between the two windows, the poison's stand (the ticks held, the share held at tick 8, the pace, the heading in degrees: each larger than what three runs of either life differ by). For the food vm-00141 showed no difference; three runs show a small one.
- **"It catches up"** (at 240,000 ticks the food held for 8 ticks or more, its heading no further off than .217 px a tick plus the slowed world's yardstick): **the window of 32 ticks, yes, for the food.** 10 ticks, .170 px a tick. Over its last six checkpoints 8.2 ticks (7 to 10) and .220. The reading was set on one checkpoint, which section 3 shows is a sample; the means say the same.
- **"It levels off below"** (the food held for 6 ticks or fewer at 240,000, the last three checkpoints not better than the three before by more than the yardstick): **the window of 8 ticks, yes.** 6 ticks; 5.33 against 5.33 ticks, .377 against .377 px a tick.
- **"Still rising":** neither life, for the food. The poison with the window of 32 fell in the last quarter (section 5).
- The readings named the food. The poison was to be read the same way: with the window of 32 it is level at 130,000 to 180,000 ticks and about 2 ticks behind after; with the window of 8 it levelled off far below.

## My expectations (written in the task plan before any life)

- **The yardstick, "wider than in the world not slowed; up to a tick of either reach, .10 of the food's pace, .15 of the poison's, .10 px a tick of the food's heading":** the bounds held (a tick; .038 and .082; .103 and .086; .056 and .062). "Wider" is right for the pace and the heading and wrong for the shares held and the ticks held (section 1).
- **"The poison's 6 ticks against 4 to stand and the smaller differences between the windows not to":** right for the poison. For the food there was no difference in vm-00141 to stand or fall; three runs show one.
- **The window of 8 at 240,000 ticks, "the food held for 5 ticks (4 to 6)":** right (5.0 over the last quarter, 4 to 6; 6 at the last tick). **"Levels off below, two in three":** it did.
- **"The pace catches up (.90 or more), the heading does not (.40 to .47 px a tick)":** wrong for the pace (.801 over the last quarter), about right for the heading (.385).
- **The window of 32 at 240,000 ticks, "ahead of the window of 8, behind the life not slowed: the heading .33 to .42 px a tick, the food held for 6 ticks (5 to 7), the poison for 8 (7 to 9)":** wrong for the food. No difference from the life not slowed is seen: 8.2 ticks and .220 px a tick. The poison: 8.2 ticks (7 to 9) in the third quarter and 6.5 (5 to 8) in the last. **"That it reaches the food's 9 ticks: one chance in six":** it reached the life not slowed's level, which over six moments is 7.8 ticks, not 9.
- **"So my answer beforehand is: for the pace yes, for the place no":** wrong both ways. With the window of 8 more ticks bring neither; with the window of 32 they bring both.
- I had no expectation of the swing between checkpoints or of the shared drift; both were found on the way.

## What it says

- **Slowed 4 times, the CNN's dream of the food is mended by a window that covers as much world time, given a longer life.** With the window of 32 ticks no difference from the dream not slowed is seen from about 130,000 ticks on: held as long, as near its heading, as near its pace, each to about a tick or a few hundredths. With the window of 8 ticks the dream levels off at 5 ticks however long the life; at 60,000 ticks the window of 32 held the food for 4 to 5. The poison comes level and is then 2 ticks behind.
- **That is one step of the dial and two windows.** Whether a window between 8 and 32 ticks would do, whether fewer than 130,000 ticks would, and how either need grows with the slowing, was not tested.
- **vm-00141's picture of a slowed dream was a young life's.** "A rolled tick loses as much as before" holds for the first 60,000 ticks and not after. "A window 4 times longer does nothing for the CNN's food" was one run of each at 60,000 ticks. What vm-00141 said of the world slowed 16 times (a dream rolled on sharp frames has nowhere to keep a part of a pixel) is not touched by this: the food moves .375 px a tick here and .094 there.
- **If a longer window is the way, its cost is what will bind.** A life of 240,000 ticks took 76 minutes with either window in the CNN. In the transformer a window of 32 ticks ran 9.4 times slower than 8 (vm-00141). Whether the same world time can be shown in fewer frames is open: 8 frames spread 4 ticks apart were level with the window of 32 for the poison at 60,000 ticks and not for the food (vm-00141, one run), and were not run long.
- **A checkpoint is a sample of a life, and its moment counts for more than its run.** For this CNN the food's reach swings by up to 4 ticks from one checkpoint to the next in every run alike. A reading should be a mean over checkpoints; two runs at one tick do not give its uncertainty.
- **A part of the heading's error is a drift tied to the moment of the life.** All dreamed discs of a kind share it; it is a third to two thirds of the CNN's squared heading error, the same in two runs and in two nets at the same tick, and the swing of a checkpoint goes with its size. In the slowed world about a third of it goes with the way the life's own discs of that kind are moving at that tick. My reading is that a model taught by the newest tick alone keeps some of the present in its weights (the black life of vm-00126 and the fast weights of vm-00130 did so on purpose). It is not tested, the transformer does not settle it, and most of the drift is not accounted for.
- **The drift is a part, not the whole.** Without it the window of 8 is still .298 px a tick off its heading where the window of 32 is .208.

## Next, for the owner's word

Nothing is started.

1. **Which window, and how long** (no new code; my recommendation): vm-00141's spread window CS4w (8 frames 4 ticks apart, the cost of a window of 8) and a window of 16 ticks, each for 240,000 ticks, scored at every checkpoint beside this experiment's two lives. Together 76 minutes on one card. It says whether the cost of a window of 32 is needed, which decides what the dial's next step costs.
2. **Memory in the CNN's update** (a few lines in `dream_cnn.py`: a batch of stored windows beside the newest): does the shared drift go, and how much of the heading comes with it? Not slowed and slowed 4 times, scored at every checkpoint. It tests my reading of section 7.
3. **The dial's next step** (the world slowed 16 times with a window over as much world time, 960,000 ticks: about 5 hours in the CNN if a window of 128 ticks runs as fast as these) and what the universal model takes from this (a window in world time; lives scored at several checkpoints).
4. Still open from vm-00141: a dream that keeps a part of a pixel (the frame fed back soft with a loss on dreamed ticks; the code model in the slowed world; the owner's movement vectors), which is what vm-00141 found the world slowed 16 times to ask for.

## Limits

- **One seed, one world.** The three runs to 60,000 ticks share seed, world and first weights. The second half of each long life has one run.
- **The CNN that sees only.** The transformer was not run long (a life of 240,000 ticks with the window of 32 would take about 12 hours). Whether the universal model comes level the same way is not known.
- **Slowed 4 times only, and two windows.** Nothing here speaks for the world slowed 16 times, for a window between 8 and 32 ticks, or for how the need grows with the slowing.
- **Equal world time is 4 times the steps of learning** for the slowed life. The comparison is the owner's (as much of the world seen), not an equal budget.
- **The life not slowed is six moments** (two runs that go together), so its means are good to about a tick (7.8 ± 0.7 for the food, 8.5 ± 1.0 for the poison); "no difference is seen" means none of that size. It is not steady either: its next frame on the exam falls from .44 to .26 over its life.
- **The two exams are different draws of courses** (the same number of starts, discs of the same sizes). By a ruler the slowed exam is a little the harder (the food held at tick 8 in .590 of the cases against .635, the poison in .705 against .750).
- **Checkpoints are 10,000 ticks apart.** How a life's score moves between them is not seen; the standard errors take the checkpoints as independent.
- **The poison's fall in the last quarter of the long window's life is not explained.**
- **The shared drift is a count on the reader's shifts.** "Taken off" is arithmetic, not a model without the drift. One vector for all discs of a kind fits the heading a little short. What it goes with is a correlation over the 24 checkpoints of one world; the two long lives share those moments, so they are not two samples; for the food most of it is the first six checkpoints. In the world not slowed (6 moments) it is not shown for the food. No life tested the cause.
- **Section 8 is one checkpoint a life.**
- **The window of 32 has 6,912 more parameters** (its first layer).
- **"Held" is the reader's:** a disc within 2 px whatever its size. The CNN paints new discs too large in every life here (770 to 842 bright pixels at dreamed tick 16 over the new lives' checkpoints from 60,000 ticks on, where the world has 694 or 695).
- **The plan was written before the lives started and not committed before them** (commits wait for the owner's word): a copy with its time on disk is beside the lives' logs (`exp_00142/plan_before_lives.md`, 07:10; the lives started 07:13). The change to every checkpoint was made after the lives had started and is said in the plan.

## Reproduction

```bash
cd visual-motor-agent/00142-slow-longer-life
make lives                 # the four lives together on the RTX 4090 (19 and 76 minutes)
make score                 # the exam at every checkpoint of every life (a score at hand is kept)
make home                  # each life's own world at its last tick
make base                  # vm-00140's CS and YCS not slowed at 10k to 60k ticks
make first                 # vm-00141's CS4 and CS4L at 10k, 30k and 50k ticks
make test                  # 45 tests
```

The README's tables and pictures were made by scratch scripts in `exp_00142/scratch/` (not in the repository): `gen142.py` (the tables from the scored files), `common142.py`, `recent142.py`, `drift142.py` and `driftfig142.py` (section 7), `more142.py` (the counts added after the independent reading), `curves142.py` (the first picture), `build142.py` (this file from its prose and the tables) and `check142.py` (the numbers the sentences quote, counted again from the files: 119 checks, none failed). While the lives ran, `follow142.sh` scored each checkpoint as it appeared.

An independent reader (one reviewer, read-only) went through the scripts, the counts and the first form of this report. It recounted all 84 score summaries from the raw arrays and rescored four checkpoints from their weights on the CPU: no quoted number was wrong but one (the range of the bright pixels). It found that the three runs are one life (the same settings and first weights; at 60,000 ticks their weights differ by .60 to .97 of the weights' size, and they still share the drift), that the fit makes no drift on a ruler and recovers a planted one, and that the world run again equals every frame the lives kept. It found my first wording too strong in several places, and these were rewritten: "more ticks and a longer window, both in proportion" (one slowing and two windows show only that 8 ticks fail and 32 work, and the long window was level from about 130,000 ticks); "catches up" (the food, to about a tick; the poison ends 2 ticks behind; the two exams are different draws); "a drift that every dreamed disc shares" (one a kind); "follows the life's own discs" (about a third of the drift, for the food mostly the young life); the transformer (as large a drift in px a tick in the world not slowed); the yardstick (wider for the course only; "12 of 12 pairs" were four moments); and three sentences that gave my reading of the cause as a finding. The counts that answer it were added (`more142.py`). The rewritten report was not read again.

The whole dev suite: 2,309 passed, 34 skipped.

## Files

- `README.md`: this report.
- `Makefile`: the lives and the scoring.
- `images/world_time.png`: the long lives by their world time beside the life not slowed.
- `images/shared_drift.png`: the shared drift against the velocity of the life's own discs.
- Code (in `dev/`, unchanged since `exp/vm-00141`): `dream_cnn.py`, `wm_measures.py`, `world/watch_world.py`.
- Outputs (not in the repository): `~/data/research/visual-motor-agent/exp_00142/` (the lives, their scores in `<LIFE>_s1/wm/`, vm-00140's and vm-00141's lives scored at more ticks in `CS_s1`, `YCS_s1`, `CS4_s1`, `CS4L_s1`, the scratch scripts and their tables in `scratch/`, the independent reader's scripts in `review/`).
