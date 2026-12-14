# vm-00155: The Block Against the Step-by-Step Dreamer at Equal Time

**Date:** 2026-12-14
**Status:** Complete (2026-12-14; 2 new lives, seeds 1 and 2, one run each, beside 2 lives of vm-00154: a look, not a measurement); the report and its scripts read independently, and its first headline corrected on that reading (section 11)
**Source:** `exp/vm-00155` (code: `visual-motor-agent/dev/`, unchanged since `exp/vm-00154`; the lives ran `dev/latent_wm.py` as kept in `exp_00155/src/`)
**Outputs:** `~/data/research/visual-motor-agent/exp_00155/`
**Task plan:** [`../tasks/00169-block-at-equal-time.md`](../tasks/00169-block-at-equal-time.md)

## Goal

vm-00154 (the owner's idea: a model that paints 8 future frames in one pass) left two statements about that model, "the block", and our best step-by-step dreamer, SD (the same model painting one frame at a time and also taught on its own dreamed steps):

- At equal ticks of life the block is behind SD.
- At equal time it is ahead, because a tick of SD's life costs more.

The second was found after the lives by the report's reader, on one exam and single checkpoints, with a cost read off shared cards. The owner chose to make it firm: "lets do 120k ticks".

The question: **given the same time, does the block dream new discs better than SD?**

## 1. In short

**It depends on what a tick of SD is counted as, and that is not one number.** With one life alone on a card the block is far ahead in the same time. With the card full it is on the edge: ahead at dreamed tick 8 by the faster card's count, not told apart by the slower card's, and not told apart at tick 16 by either. At equal ticks the block is behind.

![The food held at dreamed tick 8 against the time a life has cost](images/time.png)

*The food held at dreamed tick 8 (the mean of the four exams) against the time a life has cost, in ticks of the block. The block's two lives are the same in every panel; SD's are stretched by the cost of its tick. Solid: seed 1; dashed: seed 2.*

**What a tick of SD costs, in ticks of the block** (section 5):

- one life alone on a card: 4.1 on the RTX 4090, 2.9 on the RTX 3090;
- two lives of one arm on the card: 3.0 and 1.9; four lives: 2.3 and 1.9;
- vm-00154's lives as they ran, in mixed company: 1.8 over the whole life (1.15 to 3.7 by stretch).

Alone on a card the card is idle most of the time under SD (busy .36 of the time on the RTX 4090). What sets SD's speed there is this code's many small steps on one CPU core, not the card. So 4.1 and 2.9 are the cost of one life by the clock, not of time on a card.

**The verdict by the count** (the plan's rule: .03 or more on both seeds on at least three exams of four; SD's second half):

| A tick of SD counted as | Pairs | SD at | Dreamed tick 8: by the rule | Exams of four with both seeds at .03 or more | The mean of the four exams, seed 1 | seed 2 | The smallest of the eight means | Dreamed tick 16: by the rule | Exams with both seeds at .03 | The mean of the four exams, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 55k 60k | **behind** | 0 | −.098 | −.054 | −.107 | **behind** | 0 | −.077 | −.038 |
| 1.25 | 4 | 45k 50k 55k 60k | **not told apart** | 0 | −.065 | +.001 | −.083 | **not told apart** | 0 | −.056 | −.009 |
| 1.5 | 5 | 40k 45k 50k 55k 60k | **not told apart** | 0 | −.022 | +.039 | −.041 | **not told apart** | 0 | −.026 | +.017 |
| 1.6 | 6 | 35k 40k 45k 50k 55k 60k | **not told apart** | 0 | −.006 | +.051 | −.021 | **not told apart** | 0 | −.013 | +.026 |
| 1.7 | 6 | 35k 40k 45k 50k 55k 60k | **not told apart** | 0 | +.003 | +.061 | −.013 | **not told apart** | 0 | −.012 | +.033 |
| 1.8 | 6 | 35k 40k 45k 50k 55k 60k | **not told apart** | 1 | +.016 | +.075 | −.003 | **not told apart** | 0 | −.001 | +.046 |
| 1.9 | 6 | 35k 40k 45k 50k 55k 60k | **not told apart** | 2 | +.028 | +.082 | +.007 | **not told apart** | 0 | +.002 | +.047 |
| 2 | 6 | 35k 40k 45k 50k 55k 60k | **ahead** | 3 | +.049 | +.096 | +.029 | **not told apart** | 1 | +.015 | +.062 |
| 2.1 | 5 | 35k 40k 45k 50k 55k | **not told apart** | 2 | +.049 | +.102 | +.027 | **not told apart** | 1 | +.018 | +.068 |
| 2.2 | 5 | 35k 40k 45k 50k 55k | **ahead** | 4 | +.056 | +.114 | +.037 | **not told apart** | 1 | +.021 | +.063 |
| 2.3 | 4 | 35k 40k 45k 50k | **ahead** | 4 | +.076 | +.128 | +.052 | **not told apart** | 1 | +.034 | +.081 |
| 2.4 | 4 | 35k 40k 45k 50k | **ahead** | 4 | +.076 | +.139 | +.051 | **ahead** | 3 | +.041 | +.086 |
| 2.5 | 3 | 35k 40k 45k | **ahead** | 4 | +.094 | +.144 | +.073 | **ahead** | 4 | +.046 | +.088 |
| 2.75 | 3 | 35k 40k 45k | **ahead** | 4 | +.103 | +.169 | +.077 | **ahead** | 4 | +.053 | +.102 |
| 3 | 2 | 35k 40k | **ahead** | 4 | +.124 | +.185 | +.094 | **ahead** | 4 | +.075 | +.119 |
| 3.5 | 1 | 35k | **ahead** | 4 | +.144 | +.237 | +.115 | **ahead** | 4 | +.083 | +.140 |

- **From 2.4 on: ahead at dreamed tick 8 and at tick 16.** At those counts the block's 120,000 ticks pay only for SD up to 50,000 ticks or less.
- **At 2.2 and 2.3: ahead at tick 8, not told apart at tick 16.** Four lives to a card on the RTX 4090 are here (2.3).
- **At 2 and 2.1: on the edge.** The plan's six pairs at 2 say "ahead" at tick 8, and "ahead" bears little there on seed 1 (section 6): it hangs on .006 on one exam, and it becomes "not told apart" with the block one checkpoint earlier or with 2.5 px in place of 2. Seed 2 is ahead by .077 to .106.
- **From 1.25 to 1.9: not told apart.** Seed 2 is level at 1.25 and ahead from about 1.5. Seed 1 is behind at 1.25 and level from about 1.6. A full RTX 3090 is here (1.9).
- **At 1 (equal ticks): behind,** as vm-00154 found.

**The other readings:**

- **At the costs of one life alone the block is far ahead of SD early in its life** (SD at 15,000 to 40,000 ticks): by .141 to .248 at tick 8 counted as 2.9, by .242 to .377 counted as 4.1. vm-00154 had shown as much on one exam.
- **Each arm at its end** (the block at 110,000 to 120,000 ticks, SD at 50,000 to 60,000): the block is higher by .048 and .083 at tick 8 and by .007 and .062 at tick 16. By the rule: ahead at tick 8 (by .003 on the exam that decides), not told apart at tick 16. SD is still rising at its end; a longer life of SD was not run.
- **The block past 60,000 ticks** improves by the rule (.145 and .123 by 120,000 ticks). Seed 2 is still rising at its end. Seed 1 has been level since 100,000 ticks.
- **Against a straight line through the last two frames** the block ends over it at tick 8 in sum, on all four exams (seed 1 by .015 to .045, seed 2 by .048 to .102), and under it at tick 16 on seven of the eight. The sum has two halves. Where a food disc keeps its course the line holds .986 to 1.000 and the block .856 to .881. Where it turns the line holds .161 to .216 and the block .376 to .483.
- **The block loses more discs outright.** At its end its dream has lost .119 and .084 of the food discs by tick 16, SD's .042 and .054.
- **Poison discs** (no rule set): the block is ahead at the three counts of the plan, and at equal ticks too. On seed 2 part of that is SD being low on poison, as in vm-00154.

What follows from it:

- **In ticks of life SD learns more from each tick.**
- **In time the block is no worse than SD from a count of about 1.6, and better from about 2.2 (at tick 8) to 2.4 (at tick 16).** Which count holds depends on how the lives are run: a full card gives 1.9 to 2.3, one life alone 2.9 to 4.1.
- **This says little about the universal model.** There the cost of a tick is not set by Python's small steps and has to be measured in its own code. Whether the order at equal ticks holds there is not known either.

A look: two seeds, one run each; SD's two lives are vm-00154's. The first form of this report said "yes, the block is better at equal time"; its independent reader found that too strong (section 11). The film: `exp_00155/videos/block_at_equal_time.mp4` (SD at 30,000 and 60,000 ticks, the block at 60,000 and 120,000, beside the world).

## 2. What was run

No new code runs in a life: `dev/latent_wm.py` as tagged in `exp/vm-00154` (the frame-code transformer: an eye turns a frame into a 4 x 4 grid of cells, a transformer works on the cells, a hand paints a frame from a code).

- **The block** (`--tokens 16 --block 8 --wide 1`): the transformer is given the last 24 frames and 8 blank future places and gives the next 8 frames in one pass.
- **SD** (`--tokens 16 --ahead 8`): the transformer gives one frame at a time, and in learning it also dreams 8 ticks on from real frames and is taught on those dreamed ticks.

**The cost of a tick.** S (the plain model), SD, the block and the block without blanks, each alone on a card for 4,000 ticks of a life; the cost is the time of ticks 2,001 to 4,000.

**Two new lives:** the block for 120,000 ticks, seeds 1 and 2, the disc world with variety (`env.renew=500`), a checkpoint every 5,000 ticks, each alone on a card. Their first 60,000 ticks are vm-00154's block lives run again.

**Beside them:** vm-00154's two lives of SD (60,000 ticks, the same world and seeds).

## 3. The measures

As in vm-00154, through `wm_measures` (nothing of a model enters): a model is shown 64 real ticks of a recorded world no life has seen, then dreams 16.

- **Four exams:** "work" (the working exam) and "spare3001" to "spare3003": recorded worlds with other discs. They are four sittings of the same checkpoints.
- **Held:** the share of new food discs found within 2 px of their true place at a dreamed tick. Beside it the centre rule, a stricter measure that does not count a disc painted at another size as in place.
- **Dreamed tick 8** is the last tick of the block's first pass; **tick 16** is past the join of two blocks.
- **A pair at equal time:** SD at T ticks beside the block at ρ x T ticks, ρ the cost of a tick of SD in ticks of the block.
- **What needs no net:** a straight line through each disc's places in the last two frames.

## 4. The readings set before the new lives were scored

From the plan (`tasks/00169-block-at-equal-time.md`). The number is the mean over the pairs; "ahead" or "behind" is .03 or more on both seeds on at least three of the four exams, otherwise "not told apart".

1. **At equal time:** the block against SD, at dreamed tick 8 and at tick 16.
2. **Does the block go on improving past 60,000 ticks?** "Still improving" if its food held at tick 8 is higher at 120,000 ticks than at 60,000 by .03 or more on both seeds (the mean of the four exams). And on how many exams its last three checkpoints are at a straight line or over it.
3. **Where** (no rule): discs that fly straight and discs that turn; what is kept through the second block.

**The plan was changed once, before any new life was scored.** It expected a tick of SD to cost about 2 ticks of the block, the ratio on vm-00154's shared cards, and the lives of 120,000 ticks were ordered for that. Measured alone on a card the ratio is 4.1 on the RTX 4090 and 2.9 on the RTX 3090 (section 5). So reading 1 is made at three costs, each with the plan's rule for a pair (SD at T ticks beside the block at its last checkpoint not after ρ x T):

| A tick of SD counted as | Where the number is from | Pairs: SD at | The block at |
|---|---|---|---|
| 2 | vm-00154's lives, four to a card; less than either cost measured alone | 35,000 to 60,000 ticks, every 5,000 (six pairs: SD's whole second half) | 70,000 to 120,000, every 10,000 |
| 2.9 | alone on the RTX 3090 | 20,000, 25,000, 30,000, 35,000, 40,000 (five pairs) | 55,000, 70,000, 85,000, 100,000, 110,000 |
| 4.1 | alone on the RTX 4090 | 15,000, 20,000, 25,000, 30,000 (four pairs) | 60,000, 80,000, 100,000, 120,000 |

- Counted as 2 the block is given less time than one life alone is due on either card. With the card full the cost is near 2 (section 5), so this is the count of a full card, not only a careful one.
- At the measured costs the block's 120,000 ticks pay for SD's first 30,000 to 40,000 only. SD's last checkpoints have no pair there: the block's life would have to be about 172,000 to 246,000 ticks.
- The RTX 3090's cost was measured after the lives, while they were being scored. The plan asks for "the lowest ρ measured on either card"; its pairs follow the rule above.

Tables added after the scores were read, without a rule: the pairs as a mean of the four exams, the discs not found at all, the poison discs, equal ticks, and the block's ticks to SD's level. Tables added after the report's independent reading, on its findings (section 10): the cost with the card full and the card's busy time, the verdict at every count from 1 to 4.5, the verdict at 2 read other ways, each arm at its end, and the straight line by the course of the disc.

What I expected, written in the plan before any new life: the block ahead at equal time at tick 8 by .03 to .08 with a tick of SD counted as 2; still improving past 60,000 ticks but more slowly; SD still ahead where discs turn.

## 5. The cost of a tick

Each arm alone on a card:

| Card | S: one frame at a time | SD: the same, taught on its own dreamed steps | BW: the block of 8 from blanks | R: the block without blanks | A tick of SD costs, in ticks of the block |
|---|---|---|---|---|---|
| RTX 4090 | 51.0 | 12.0 | 49.4 | 50.0 | 4.10 |
| RTX 3090 | 34.0 | 12.1 | 34.7 | 41.5 | 2.87 |

- **Alone on a card a tick of SD costs 4.1 ticks of the block on the RTX 4090 and 2.9 on the RTX 3090.** The speeds are steady: by stretch of 1,000 ticks after the first the ratio is 4.07 to 4.13 on the RTX 4090 and 2.80 to 2.91 on the RTX 3090.
- **SD runs at the same speed on both cards** (12.0 and 12.1 ticks a second). The block does not (49.4 and 34.7). On the RTX 4090 S, the block and the block without blanks run alike; on the RTX 3090 the block without blanks is faster (41.5).
- Each arm ran alone on its card. The other card was busy both times: a block life during the RTX 4090's timing, two scoring processes during the RTX 3090's.

**The card is not what holds SD back** (measured while the report was with its reader, who found the same):

| Card | Arm | Ticks a second (the timing runs) | The card busy, share of the time | CPU cores the process used | Card time a tick, ms | A tick of SD in ticks of the block: by the clock | by card time |
|---|---|---|---|---|---|---|---|
| RTX 4090 | SD | 12.0 | 0.36 | 1.01 | 29.6 | 4.1 | 2.6 |
| RTX 4090 | the block | 49.4 | 0.57 | 1.03 | 11.5 |  |  |
| RTX 3090 | SD | 12.1 | 0.57 | 1.01 | 47.1 | 2.9 | 2.0 |
| RTX 3090 | the block | 34.7 | 0.83 | 1.02 | 24.0 |  |  |

- Under SD alone the card is busy .36 of the time on the RTX 4090 and .57 on the RTX 3090. The process fills one CPU core in every case.
- **Counted in the card's busy time a tick of SD is 2.6 and 2.0 ticks of the block,** not 4.1 and 2.9. The busy share is nvidia-smi's, a rough measure.
- From the reader's report, not counted again by me: SD makes 3,627 launches of work on the card a tick against the block's 775; alone on the RTX 4090 with windows of 32 in a step in place of 8 the cost falls to 1.9.

**With the card full** (2 and then 4 lives of one arm at once on a card; counted on the reader's finding):

| Card | Lives of one arm on the card | The block, each life | SD, each life | A tick of SD in ticks of the block |
|---|---|---|---|---|
| RTX 4090 | 1 (the timing runs; ticks 2,001 to 4,000) | 49.4 | 12.0 | 4.1 |
| RTX 4090 | 2 | 36.0 | 12.0 to 12.3 | 3.0 |
| RTX 4090 | 4 | 18.7 to 19.0 | 8.2 | 2.3 |
| RTX 3090 | 1 (the timing runs; ticks 2,001 to 4,000) | 34.7 | 12.1 | 2.9 |
| RTX 3090 | 2 | 18.3 | 9.4 | 1.9 |
| RTX 3090 | 4 | 9.1 | 4.7 | 1.9 |

- **With four lives of one arm on a card a tick of SD costs 2.3 ticks of the block on the RTX 4090 and 1.9 on the RTX 3090.** With two lives: 3.0 and 1.9.
- On the RTX 4090 a second life of SD costs the first nothing (12.0 to 12.3 ticks a second each, as alone), and a second block life costs each a quarter of its speed (36.0 against 49.4). On the RTX 3090 both slow down.
- The experiments of this project mostly run several lives to a card. There the cost is 1.9 to 2.3, not 2.9 to 4.1.

**vm-00154's lives as they ran** (the lives of SD read here):

| Seed | Ticks 1,000 to 20,000 | 20,000 to 40,000 | 40,000 to 60,000 | The last 10,000 | The whole life |
|---|---|---|---|---|---|
| 1 | 1.15 | 1.74 | 3.07 | 3.66 | 1.79 |
| 2 | 1.15 | 1.74 | 3.09 | 3.71 | 1.79 |

- Over the whole life SD's ticks took 1.79 times the block's. By stretch it is 1.15 to 3.7: the company on the cards changed as other lives ended. vm-00154's report gave 1.7 to 2.1, read off parts of these logs.

The two long lives of this experiment:

| Life | Card | Minutes | Ticks a second |
|---|---|---|---|
| the block, seed 1 | RTX 4090 | 40 | 49.7 |
| the block, seed 2 | RTX 3090 | 59 | 33.7 |

- Seed 1 ran alone on the RTX 4090 at the speed of its timing run. Seed 2 shared the RTX 3090 for about five minutes with the scoring of SD's first half (ticks 20,000 to 30,000 at 29.3 ticks a second against 34.2 after).

## 6. Reading 1: at equal time

### At the three counts of the plan

| A tick of SD counted as | Dreamed tick | Pairs | By the rule | Exams of four with both seeds at .03 or more | The smallest of the eight means | By the centre rule | The same verdict with any one pair left out (of the ways) | The last pair alone | Pairs with the block higher, of pairs x exams, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 8 | 6 | **ahead** | 3 | +.029 | not told apart | 6 of 6 | ahead | 23 of 24 | 24 of 24 |
| 2 | 16 | 6 | **not told apart** | 1 | +.001 | not told apart | 6 of 6 | not told apart | 16 of 24 | 24 of 24 |
| 2.9 | 8 | 5 | **ahead** | 4 | +.141 | ahead | 5 of 5 | ahead | 20 of 20 | 20 of 20 |
| 2.9 | 16 | 5 | **ahead** | 4 | +.051 | ahead | 5 of 5 | ahead | 19 of 20 | 20 of 20 |
| 4.1 | 8 | 4 | **ahead** | 4 | +.242 | ahead | 4 of 4 | ahead | 16 of 16 | 16 of 16 |
| 4.1 | 16 | 4 | **ahead** | 4 | +.089 | ahead | 4 of 4 | ahead | 16 of 16 | 16 of 16 |

Pair by pair, as the mean of the four exams:

| Counted as | SD at | The block at | Dreamed tick 8: SD, seed 1 and seed 2 | The block | The block less SD, seed 1 | seed 2 | Dreamed tick 16: the block less SD, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|
| 2 | 35,000 | 70,000 | .494 and .457 | .544 and .592 | +.050 | +.135 | +.023 | +.078 |
| 2 | 40,000 | 80,000 | .521 and .523 | .587 and .610 | +.067 | +.086 | +.047 | +.054 |
| 2 | 45,000 | 90,000 | .551 and .517 | .585 and .646 | +.035 | +.129 | +.000 | +.077 |
| 2 | 50,000 | 100,000 | .574 and .559 | .626 and .653 | +.052 | +.094 | +.015 | +.067 |
| 2 | 55,000 | 110,000 | .586 and .617 | .645 and .659 | +.058 | +.042 | +.000 | +.034 |
| 2 | 60,000 | 120,000 | .605 and .606 | .637 and .693 | +.032 | +.087 | +.004 | +.065 |
| 2.9 | 20,000 | 55,000 | .279 and .255 | .503 and .543 | +.224 | +.288 | +.070 | +.111 |
| 2.9 | 25,000 | 70,000 | .334 and .343 | .544 and .592 | +.209 | +.249 | +.086 | +.104 |
| 2.9 | 30,000 | 85,000 | .459 and .322 | .577 and .616 | +.118 | +.293 | +.047 | +.133 |
| 2.9 | 35,000 | 100,000 | .494 and .457 | .626 and .653 | +.133 | +.196 | +.070 | +.127 |
| 2.9 | 40,000 | 110,000 | .521 and .523 | .645 and .659 | +.124 | +.136 | +.064 | +.090 |
| 4.1 | 15,000 | 60,000 | .215 and .157 | .492 and .571 | +.277 | +.414 | +.093 | +.142 |
| 4.1 | 20,000 | 80,000 | .279 and .255 | .587 and .610 | +.308 | +.354 | +.129 | +.158 |
| 4.1 | 25,000 | 100,000 | .334 and .343 | .626 and .653 | +.292 | +.310 | +.133 | +.154 |
| 4.1 | 30,000 | 120,000 | .459 and .322 | .637 and .693 | +.178 | +.371 | +.082 | +.192 |

- **The block is higher on every pair, on both seeds, at dreamed tick 8.**
- **The lead is largest early and narrows as SD climbs.** Counted as 2.9: from .224 and .288 on the first pair to .124 and .136 on the last. SD gains fastest early in its life (from .215 and .157 at 15,000 ticks to .494 and .457 at 35,000).
- **At 2.9 and 4.1 the pairs set the block late in its life beside SD early in its own.** SD at 45,000 ticks and later has no pair there. vm-00154 already had SD's first half and the block at 60,000 ticks on one exam; what is new at these counts is four exams and that the block went on improving.

The mean of the pairs on each exam, by the rule's measure and by others:

| Counted as | Dreamed tick | Measure | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 | The mean of the four exams, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 8 | food within 2 px (the rule's measure) | +.078 | +.102 | +.036 | +.098 | +.029 | +.077 | +.053 | +.106 | +.049 | +.096 |
| 2 | 8 | food, the centre rule | +.081 | +.101 | +.027 | +.091 | +.028 | +.078 | +.056 | +.106 | +.048 | +.094 |
| 2 | 8 | poison within 2 px | +.165 | +.293 | +.157 | +.282 | +.155 | +.298 | +.144 | +.290 | +.155 | +.291 |
| 2 | 8 | poison, the centre rule | +.168 | +.299 | +.156 | +.290 | +.156 | +.302 | +.143 | +.298 | +.156 | +.297 |
| 2 | 8 | food not found at all (higher: the block loses more) | +.011 | +.013 | +.013 | +.010 | +.009 | +.014 | +.012 | +.010 | +.011 | +.012 |
| 2 | 8 | poison not found at all | +.010 | −.004 | +.014 | −.011 | +.004 | −.005 | +.012 | −.004 | +.010 | −.006 |
| 2 | 16 | food within 2 px (the rule's measure) | +.032 | +.074 | +.008 | +.048 | +.001 | +.056 | +.020 | +.072 | +.015 | +.062 |
| 2 | 16 | food, the centre rule | +.025 | +.074 | +.005 | +.047 | −.002 | +.052 | +.021 | +.073 | +.012 | +.061 |
| 2 | 16 | poison within 2 px | +.143 | +.252 | +.116 | +.244 | +.167 | +.226 | +.158 | +.262 | +.146 | +.246 |
| 2 | 16 | poison, the centre rule | +.142 | +.252 | +.118 | +.247 | +.169 | +.224 | +.169 | +.265 | +.149 | +.247 |
| 2 | 16 | food not found at all (higher: the block loses more) | +.098 | +.025 | +.125 | +.042 | +.128 | +.035 | +.101 | +.028 | +.113 | +.033 |
| 2 | 16 | poison not found at all | +.074 | +.006 | +.068 | −.001 | +.048 | −.002 | +.055 | +.000 | +.061 | +.001 |
| 2.9 | 8 | food within 2 px (the rule's measure) | +.184 | +.230 | +.152 | +.239 | +.141 | +.212 | +.170 | +.248 | +.162 | +.232 |
| 2.9 | 8 | food, the centre rule | +.185 | +.236 | +.150 | +.240 | +.138 | +.220 | +.170 | +.255 | +.161 | +.237 |
| 2.9 | 8 | poison within 2 px | +.312 | +.436 | +.324 | +.421 | +.285 | +.416 | +.284 | +.401 | +.301 | +.419 |
| 2.9 | 8 | poison, the centre rule | +.318 | +.437 | +.332 | +.436 | +.285 | +.419 | +.288 | +.407 | +.306 | +.425 |
| 2.9 | 8 | food not found at all (higher: the block loses more) | +.009 | −.010 | +.011 | −.005 | +.005 | −.005 | +.004 | −.010 | +.007 | −.007 |
| 2.9 | 8 | poison not found at all | −.017 | −.044 | −.009 | −.042 | −.011 | −.029 | −.009 | −.036 | −.011 | −.038 |
| 2.9 | 16 | food within 2 px (the rule's measure) | +.089 | +.125 | +.051 | +.098 | +.071 | +.118 | +.059 | +.111 | +.068 | +.113 |
| 2.9 | 16 | food, the centre rule | +.085 | +.128 | +.054 | +.096 | +.070 | +.113 | +.059 | +.113 | +.067 | +.112 |
| 2.9 | 16 | poison within 2 px | +.218 | +.279 | +.194 | +.271 | +.226 | +.272 | +.233 | +.288 | +.218 | +.277 |
| 2.9 | 16 | poison, the centre rule | +.214 | +.276 | +.189 | +.264 | +.225 | +.275 | +.241 | +.292 | +.217 | +.277 |
| 2.9 | 16 | food not found at all (higher: the block loses more) | +.048 | −.061 | +.052 | −.071 | +.065 | −.064 | +.056 | −.070 | +.055 | −.066 |
| 2.9 | 16 | poison not found at all | +.005 | −.080 | +.012 | −.082 | +.003 | −.093 | +.006 | −.071 | +.006 | −.081 |
| 4.1 | 8 | food within 2 px (the rule's measure) | +.290 | +.377 | +.242 | +.361 | +.253 | +.333 | +.271 | +.377 | +.264 | +.362 |
| 4.1 | 8 | food, the centre rule | +.292 | +.380 | +.237 | +.361 | +.257 | +.336 | +.279 | +.383 | +.266 | +.365 |
| 4.1 | 8 | poison within 2 px | +.403 | +.551 | +.422 | +.536 | +.400 | +.520 | +.375 | +.512 | +.400 | +.530 |
| 4.1 | 8 | poison, the centre rule | +.416 | +.561 | +.419 | +.549 | +.401 | +.521 | +.374 | +.525 | +.402 | +.539 |
| 4.1 | 8 | food not found at all (higher: the block loses more) | −.012 | −.059 | −.009 | −.038 | −.012 | −.043 | −.007 | −.050 | −.010 | −.048 |
| 4.1 | 8 | poison not found at all | −.038 | −.112 | −.038 | −.102 | −.034 | −.091 | −.029 | −.095 | −.035 | −.100 |
| 4.1 | 16 | food within 2 px (the rule's measure) | +.126 | +.178 | +.089 | +.170 | +.116 | +.151 | +.105 | +.146 | +.109 | +.161 |
| 4.1 | 16 | food, the centre rule | +.123 | +.177 | +.090 | +.172 | +.113 | +.154 | +.108 | +.145 | +.109 | +.162 |
| 4.1 | 16 | poison within 2 px | +.257 | +.314 | +.244 | +.308 | +.264 | +.289 | +.265 | +.318 | +.257 | +.307 |
| 4.1 | 16 | poison, the centre rule | +.256 | +.315 | +.243 | +.309 | +.259 | +.291 | +.272 | +.324 | +.257 | +.310 |
| 4.1 | 16 | food not found at all (higher: the block loses more) | −.042 | −.242 | −.021 | −.243 | −.031 | −.236 | −.037 | −.247 | −.032 | −.242 |
| 4.1 | 16 | poison not found at all | −.076 | −.233 | −.068 | −.228 | −.064 | −.232 | −.057 | −.221 | −.066 | −.229 |

- **Counted as 2 the centre rule and the rule's own measure give the same numbers within .01.** The verdicts differ because seed 1 is at the mark: .036 and .029 on two exams by the one, .027 and .028 by the other.
- **At tick 16, counted as 2, seed 2 leads on all four exams (.048 to .074) and seed 1 on one by .03 (.032).** The rule asks both seeds.
- With any one pair left out every verdict of the first table stays as it is.

### By the count (added after the report's reading)

The same rule at every count from 1 to 4.5, on SD's second half (the table in section 1) and on every checkpoint of SD that has a pair:

| A tick of SD counted as | Pairs | SD at | Dreamed tick 8: by the rule | Exams of four with both seeds at .03 or more | The mean of the four exams, seed 1 | seed 2 | The smallest of the eight means | Dreamed tick 16: by the rule | Exams with both seeds at .03 | The mean of the four exams, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 55k 60k | **behind** | 0 | −.098 | −.054 | −.107 | **behind** | 0 | −.077 | −.038 |
| 1.25 | 4 | 45k 50k 55k 60k | **not told apart** | 0 | −.065 | +.001 | −.083 | **not told apart** | 0 | −.056 | −.009 |
| 1.5 | 5 | 40k 45k 50k 55k 60k | **not told apart** | 0 | −.022 | +.039 | −.041 | **not told apart** | 0 | −.026 | +.017 |
| 1.6 | 6 | 35k 40k 45k 50k 55k 60k | **not told apart** | 0 | −.006 | +.051 | −.021 | **not told apart** | 0 | −.013 | +.026 |
| 1.7 | 6 | 35k 40k 45k 50k 55k 60k | **not told apart** | 0 | +.003 | +.061 | −.013 | **not told apart** | 0 | −.012 | +.033 |
| 1.8 | 6 | 35k 40k 45k 50k 55k 60k | **not told apart** | 1 | +.016 | +.075 | −.003 | **not told apart** | 0 | −.001 | +.046 |
| 1.9 | 7 | 30k 35k 40k 45k 50k 55k 60k | **not told apart** | 2 | +.031 | +.102 | +.013 | **not told apart** | 0 | +.002 | +.054 |
| 2 | 7 | 30k 35k 40k 45k 50k 55k 60k | **ahead** | 3 | +.047 | +.118 | +.029 | **not told apart** | 1 | +.013 | +.068 |
| 2.1 | 6 | 30k 35k 40k 45k 50k 55k | **not told apart** | 2 | +.046 | +.127 | +.027 | **not told apart** | 1 | +.015 | +.073 |
| 2.2 | 7 | 25k 30k 35k 40k 45k 50k 55k | **ahead** | 4 | +.071 | +.145 | +.051 | **not told apart** | 1 | +.024 | +.070 |
| 2.3 | 6 | 25k 30k 35k 40k 45k 50k | **ahead** | 4 | +.087 | +.160 | +.063 | **not told apart** | 1 | +.033 | +.083 |
| 2.4 | 6 | 25k 30k 35k 40k 45k 50k | **ahead** | 4 | +.091 | +.176 | +.066 | **not told apart** | 2 | +.041 | +.091 |
| 2.5 | 5 | 25k 30k 35k 40k 45k | **ahead** | 4 | +.107 | +.191 | +.089 | **ahead** | 4 | +.045 | +.094 |
| 2.75 | 6 | 20k 25k 30k 35k 40k 45k | **ahead** | 4 | +.139 | +.218 | +.117 | **ahead** | 4 | +.058 | +.107 |
| 3 | 5 | 20k 25k 30k 35k 40k | **ahead** | 4 | +.161 | +.257 | +.139 | **ahead** | 4 | +.071 | +.125 |
| 3.5 | 4 | 20k 25k 30k 35k | **ahead** | 4 | +.204 | +.295 | +.183 | **ahead** | 4 | +.091 | +.145 |
| 4 | 4 | 15k 20k 25k 30k | **ahead** | 4 | +.264 | +.362 | +.242 | **ahead** | 4 | +.109 | +.161 |
| 4.5 | 3 | 15k 20k 25k | **ahead** | 4 | +.302 | +.373 | +.277 | **ahead** | 4 | +.116 | +.160 |

- **The verdict turns between 1.9 and 2.2.** At 1: behind. From 1.25 to 1.9: not told apart. At 2: ahead on three exams. At 2.1: not told apart (two exams). From 2.2: ahead on all four at tick 8. At tick 16 it is ahead from 2.4 on SD's second half, and from 2.5 on every checkpoint that has a pair.
- **The two counts of a full card fall on either side:** 1.9 (not told apart; seed 1 +.028, seed 2 +.082) and 2.3 (ahead at tick 8, not told apart at tick 16).
- Between counts the pairs change, so a row is not the row above it shifted: at 2.1 SD at 60,000 ticks drops out.

### How much "ahead" bears at 2

| Read | By the rule | Exams with both seeds at .03 | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|
| as in the plan: the block at twice SD's ticks, within 2 px | **ahead** | 3 | +.078 | +.102 | +.036 | +.098 | +.029 | +.077 | +.053 | +.106 |
| the block one checkpoint earlier (twice SD's ticks less 5,000) | **not told apart** | 2 | +.052 | +.087 | +.005 | +.078 | +.007 | +.073 | +.038 | +.105 |
| the block one checkpoint later (plus 5,000; five pairs: SD at 35,000 to 55,000) | **ahead** | 3 | +.083 | +.107 | +.028 | +.097 | +.032 | +.105 | +.057 | +.132 |
| within 1 px | **ahead** | 4 | +.064 | +.113 | +.037 | +.120 | +.050 | +.084 | +.058 | +.115 |
| within 1.5 px | **ahead** | 4 | +.085 | +.118 | +.039 | +.109 | +.042 | +.090 | +.068 | +.117 |
| within 2.5 px | **not told apart** | 2 | +.046 | +.086 | +.010 | +.066 | +.005 | +.051 | +.052 | +.099 |
| within 3 px | **not told apart** | 2 | +.033 | +.070 | +.008 | +.052 | +.002 | +.051 | +.044 | +.098 |
| within 4 px | **not told apart** | 1 | +.026 | +.063 | −.005 | +.029 | −.003 | +.042 | +.032 | +.071 |

| A tick of SD counted as | Pairs | Draws in which the rule says ahead | not told apart | behind |
|---|---|---|---|---|
| 1.75 | 6 | 0.00 | 1.00 | 0.00 |
| 1.9 | 6 | 0.14 | 0.86 | 0.00 |
| 2 | 6 | 0.77 | 0.23 | 0.00 |
| 2.1 | 5 | 0.67 | 0.33 | 0.00 |
| 2.3 | 4 | 0.99 | 0.01 | 0.00 |
| 2.5 | 3 | 1.00 | 0.00 | 0.00 |

- **On seed 1 the verdict hangs on .006.** Its four exam means are .078, .036, .029 and .053; three have to be .03 or more.
- **With the block one checkpoint earlier it is "not told apart"** (seed 1: .052, .005, .007, .038). One checkpoint later it stays "ahead" on three exams.
- **It depends on the 2 px.** Within 1 or 1.5 px the block is ahead on all four exams. Within 2.5 px or more it is not told apart: the block's lead is in discs put close to their place.
- **With the exams' worlds drawn again the rule says "ahead" in .77 of the draws at 2,** in .14 at 1.9 and in .99 at 2.3.
- **Two runs of one block life differ by .014 to .036 as a mean of the four exams** (section 9), and the difference keeps its sign from one checkpoint to the next, so a mean over six checkpoints does not remove it. Seed 1's lead is .032 to .067 by pair: on two of the six pairs it is no larger than that. SD's lives have one run each.

### Against SD's end

| Dreamed tick | By the rule | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 | The mean of the four exams, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | **ahead** | +.074 | +.098 | +.029 | +.083 | +.033 | +.064 | +.057 | +.087 | +.048 | +.083 |
| 16 | **not told apart** | +.018 | +.066 | +.004 | +.048 | +.000 | +.059 | +.004 | +.077 | +.007 | +.062 |

| A tick of SD counted as | Pairs | Of them with the block at 120,000 ticks | Dreamed tick 8: by the rule | The mean of the four exams, seed 1 | seed 2 | The smallest of the eight means | Dreamed tick 16: by the rule | The mean of the four exams, seed 1 | seed 2 | The smallest of the eight means |
|---|---|---|---|---|---|---|---|---|---|---|
| 2.9 | 9 | 4 | **ahead** | +.116 | +.182 | +.097 | **ahead** | +.047 | +.096 | +.036 |
| 4.1 | 10 | 7 | **ahead** | +.155 | +.233 | +.130 | **ahead** | +.068 | +.119 | +.056 |

- **Each arm at its end:** the block's last three checkpoints are higher than SD's by .048 and .083 at tick 8, and by .007 and .062 at tick 16. By the rule it is ahead at tick 8, on seed 1 by .029 and .033 on two exams, and not told apart at tick 16.
- **The rule to the letter** sets every later checkpoint of SD beside the block's last one. The block stays ahead at both ticks at both measured costs, with a smaller mean lead than the pairs of the first table give (.116 and .182 at 2.9 where those give .162 and .232).
- **So at the costs of one life alone the block is not behind SD's whole life of 60,000 ticks, and at tick 8 it is ahead of it.** How far ahead it would be with all the time it is due (172,000 to 246,000 ticks) is not known: seed 1 has been level since 100,000 ticks.
- **Past SD's 60,000 ticks nothing is known.** SD is still rising at its end (by .031 and .047 over its last 10,000 ticks).

## 7. Reading 2: the block past 60,000 ticks

| Life | Dreamed tick | 55k | 60k | 65k | 70k | 75k | 80k | 85k | 90k | 95k | 100k | 105k | 110k | 115k | 120k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| the block, seed 1 | 8 | .503 | .492 | .506 | .544 | .554 | .587 | .577 | .585 | .593 | .626 | .624 | .645 | .629 | .637 |
| the block, seed 2 | 8 | .543 | .571 | .569 | .592 | .621 | .610 | .616 | .646 | .653 | .653 | .657 | .659 | .678 | .693 |
| the block, seed 1 | 16 | .129 | .131 | .133 | .154 | .157 | .188 | .180 | .175 | .186 | .201 | .207 | .205 | .201 | .214 |
| the block, seed 2 | 16 | .155 | .160 | .167 | .189 | .191 | .202 | .193 | .223 | .222 | .239 | .247 | .238 | .260 | .252 |

| Life | Dreamed tick | 15k | 20k | 25k | 30k | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SD, seed 1 | 8 | .215 | .279 | .334 | .459 | .494 | .521 | .551 | .574 | .586 | .605 |
| SD, seed 2 | 8 | .157 | .255 | .343 | .322 | .457 | .523 | .517 | .559 | .617 | .606 |
| SD, seed 1 | 16 | .039 | .059 | .068 | .132 | .131 | .141 | .175 | .186 | .205 | .210 |
| SD, seed 2 | 16 | .018 | .044 | .085 | .060 | .112 | .148 | .146 | .172 | .204 | .187 |

| | Seed 1 | Seed 2 | By the rule |
|---|---|---|---|
| The food held at dreamed tick 8 at 120,000 ticks less at 60,000 (the mean of the four exams) | +.145 | +.123 | still improving |
| The same for the mean of 110,000 to 120,000 less the mean of 55,000 to 65,000 | +.136 | +.116 | |
| Exams of four on which the block's mean over 110,000 to 120,000 ticks is at a straight line through the last two frames or over it | 4 | 4 | |
| The same at dreamed tick 16 | 0 | 1 | |

| | Seed 1 | Seed 2 |
|---|---|---|
| Dreamed tick 8: the block at 120,000 ticks less at 100,000 | +.011 | +.041 |
| Dreamed tick 8: SD at 60,000 ticks less at 50,000 | +.031 | +.047 |
| Dreamed tick 16: the block at 120,000 ticks less at 100,000 | +.014 | +.013 |
| Dreamed tick 16: SD at 60,000 ticks less at 50,000 | +.024 | +.015 |
| Dreamed tick 8: SD's best checkpoint, and the block's first checkpoint from which it stays at that level or over | .605 at 60,000 ticks; the block from 100,000 ticks on | .617 at 55,000 ticks; the block from 90,000 ticks on |
| Dreamed tick 16: SD's best checkpoint, and the block's first checkpoint from which it stays at that level or over | .210 at 60,000 ticks; the block from 120,000 ticks on | .204 at 55,000 ticks; the block from 90,000 ticks on |

- **Still improving, by the rule:** the food held at tick 8 is higher at 120,000 ticks than at 60,000 by .145 and .123. The last three checkpoints against the first three: .136 and .116.
- **Seed 2 is still rising at its end** (.041 over its last 20,000 ticks). **Seed 1 has been level since 100,000 ticks** (.011 over them, less than two runs differ by).
- **Against SD's level:**

| SD's level | Seed 1: the level | the block's checkpoint | Seed 2: the level | the block's checkpoint | That many ticks of the block as a share of the time of SD's 60,000 ticks, a tick of SD counted as 2 (seed 1 and seed 2) | counted as 2.9 | counted as 4.1 |
|---|---|---|---|---|---|---|---|
| at 60,000 ticks | .605 | 100,000 | .606 | 75,000 | 0.83 and 0.62 | 0.58 and 0.44 | 0.41 and 0.31 |
| the mean of 50,000 to 60,000 ticks | .589 | 95,000 | .594 | 75,000 | 0.79 and 0.62 | 0.55 and 0.44 | 0.39 and 0.31 |

- The block needs 1.25 to 1.7 times SD's ticks to reach SD's level of 60,000 ticks. Against SD's best checkpoint seed 2 needs 90,000 ticks, not 75,000. At tick 16 seed 1 reaches SD's best only at its last checkpoint.

Against a straight line through the last two frames, which needs no net:

| Exam | Dreamed tick 8: a straight line through the last two frames | The block, 110,000 to 120,000 ticks | SD, 50,000 to 60,000 ticks | Dreamed tick 16: a straight line | The block | SD |
|---|---|---|---|---|---|---|
| work | .635 | .666 and .682 | .592 and .585 | .297 | .221 and .273 | .202 and .207 |
| spare3001 | .570 | .615 and .672 | .586 and .589 | .246 | .201 and .238 | .197 and .189 |
| spare3002 | .602 | .626 and .673 | .594 and .609 | .246 | .206 and .247 | .206 and .188 |
| spare3003 | .625 | .640 and .680 | .583 and .593 | .246 | .199 and .242 | .195 and .165 |

| Exam | Dreamed tick 8: the block less the line | SD less the line | Dreamed tick 16: the block less the line | SD less the line | Poison, dreamed tick 8: the block less the line | SD less the line |
|---|---|---|---|---|---|---|
| work | +.031 and +.048 | −.043 and −.050 | −.076 and −.024 | −.094 and −.090 | +.019 and +.050 | −.146 and −.212 |
| spare3001 | +.045 and +.102 | +.016 and +.018 | −.045 and −.008 | −.049 and −.057 | −.001 and +.023 | −.136 and −.214 |
| spare3002 | +.025 and +.072 | −.008 and +.007 | −.040 and +.001 | −.040 and −.059 | −.008 and +.005 | −.161 and −.247 |
| spare3003 | +.015 and +.055 | −.042 and −.032 | −.048 and −.004 | −.051 and −.081 | +.035 and +.064 | −.094 and −.205 |

- **In sum the block's last three checkpoints are over the line at dreamed tick 8 on all four exams and both seeds.** The margin is small on seed 1 (.015 to .045; under .03 on two exams) and larger on seed 2 (.048 to .102).
- SD's last three checkpoints are over the line on three of the eight (spare3001 on both seeds, spare3002 on seed 2).
- **At tick 16 the block is under the line** on seven of the eight, by up to .076. SD is under it on all eight.

**The sum has two halves** (found by the reader, counted again):

| Discs | Course | Share of the cases | A straight line through the last two frames | The block, seed 1 | seed 2 | SD, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|
| food | keeps its course | .475 to .574 | .986 to 1.000 | .856 to .868 | .870 to .881 | .762 to .772 | .751 to .786 |
| food | turns | .426 to .525 | .161 to .216 | .376 to .407 | .430 to .483 | .362 to .423 | .361 to .422 |
| poison | keeps its course | .605 to .668 | .950 to .967 | .842 to .861 | .863 to .881 | .656 to .697 | .590 to .604 |
| poison | turns | .332 to .395 | .332 to .450 | .564 to .618 | .585 to .667 | .490 to .583 | .381 to .488 |

- **Where a food disc keeps its course the line is right nearly always (.986 to 1.000)** and the block holds .856 to .881, SD .751 to .786. Both are under the line there.
- **Where a food disc turns the line fails (.161 to .216)** and the block holds .376 to .483, SD .361 to .423.
- So "over the line" means the block gains more on the discs that turn than it gives up on those that fly straight. It does not yet do what a ruler does on a straight flight.

## 8. Reading 3: where

By the course of the disc over the dreamed ticks:

| Discs | Course | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|
| food | keeps its course | +.115 | +.151 | +.110 | +.108 | +.093 | +.144 | +.109 | +.139 |
| food | turns | +.028 | +.035 | −.031 | +.089 | −.041 | +.005 | −.007 | +.070 |
| poison | keeps its course | +.203 | +.314 | +.229 | +.337 | +.209 | +.347 | +.181 | +.326 |
| poison | turns | +.090 | +.250 | +.043 | +.197 | +.052 | +.203 | +.086 | +.234 |

| Discs | Course | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|
| food | keeps its course | +.260 | +.303 | +.234 | +.295 | +.240 | +.306 | +.240 | +.306 |
| food | turns | +.081 | +.132 | +.077 | +.188 | +.032 | +.110 | +.095 | +.185 |
| poison | keeps its course | +.370 | +.478 | +.395 | +.485 | +.358 | +.491 | +.343 | +.449 |
| poison | turns | +.196 | +.352 | +.214 | +.322 | +.144 | +.273 | +.193 | +.327 |

| Discs | Course | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|
| food | keeps its course | +.381 | +.486 | +.338 | +.450 | +.351 | +.443 | +.373 | +.486 |
| food | turns | +.166 | +.231 | +.154 | +.282 | +.147 | +.214 | +.159 | +.259 |
| poison | keeps its course | +.459 | +.613 | +.496 | +.603 | +.470 | +.621 | +.424 | +.588 |
| poison | turns | +.291 | +.425 | +.306 | +.430 | +.266 | +.326 | +.301 | +.396 |

- **Counted as 2 the block's lead on food is on discs that keep their course** (+.093 to +.151 on every exam and seed). **Where a food disc turns the two are not told apart:** seed 1 is at −.041 to +.028, seed 2 at +.005 to +.089.
- At the costs of one life alone the block is ahead on both, by about half as much where discs turn, or less.
- On poison the block is ahead on both courses at every count.

Where a food disc is in the dream:

| Counted as | Dreamed tick | Arm | Within 2 px | 2 to 4 px away | Over 4 px away | Not found at all |
|---|---|---|---|---|---|---|
| 2 | 8 | SD | .555 and .546 | .259 and .263 | .184 and .187 | .002 and .003 |
| 2 | 8 | the block | .604 and .642 | .223 and .218 | .160 and .124 | .014 and .015 |
| 2 | 16 | SD | .174 and .161 | .225 and .209 | .542 and .550 | .058 and .080 |
| 2 | 16 | the block | .189 and .224 | .206 and .225 | .434 and .439 | .171 and .113 |
| 2.9 | 8 | SD | .417 and .380 | .283 and .297 | .289 and .300 | .010 and .023 |
| 2.9 | 8 | the block | .579 and .613 | .227 and .232 | .177 and .139 | .017 and .016 |
| 2.9 | 16 | SD | .106 and .090 | .172 and .153 | .586 and .564 | .136 and .193 |
| 2.9 | 16 | the block | .174 and .203 | .197 and .220 | .439 and .450 | .191 and .127 |
| 4.1 | 8 | SD | .322 and .269 | .279 and .287 | .371 and .380 | .027 and .063 |
| 4.1 | 8 | the block | .586 and .632 | .226 and .217 | .171 and .136 | .017 and .016 |
| 4.1 | 16 | SD | .074 and .052 | .131 and .105 | .582 and .484 | .212 and .359 |
| 4.1 | 16 | the block | .184 and .213 | .194 and .224 | .443 and .446 | .180 and .117 |

- **The block puts more food discs within 2 px and fewer far away, and it loses more outright.** Counted as 2, at tick 16: .171 and .113 of the food discs are not found at all in the block's dream, .058 and .080 in SD's.
- Counted as 4.1 it is the other way round on both seeds, and counted as 2.9 on seed 2: there SD is early in its life, when it loses many discs (the table after the next).

| Life | tick 4 | tick 6 | tick 7 | tick 8 | tick 9 | tick 10 | tick 12 | tick 14 | tick 16 |
|---|---|---|---|---|---|---|---|---|---|
| SD, seed 1 | .000 | .000 | .000 | .002 | .003 | .005 | .012 | .027 | .050 |
| SD, seed 2 | .000 | .001 | .001 | .001 | .003 | .007 | .019 | .036 | .065 |
| the block, seed 1 | .000 | .001 | .003 | .009 | .015 | .024 | .048 | .083 | .140 |
| the block, seed 2 | .000 | .001 | .004 | .011 | .018 | .023 | .035 | .057 | .095 |

- **The block starts losing discs inside its first block:** by tick 8, the last of that block, .009 and .011 of the food discs are gone (SD: .002 and .001). It loses more at every tick after. There is no jump at the join of two blocks (tick 9: .015 and .018).

| Life | 15k | 20k | 25k | 30k | 35k | 40k | 45k | 50k | 55k | 60k | 65k | 70k | 75k | 80k | 85k | 90k | 95k | 100k | 105k | 110k | 115k | 120k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SD, seed 1 | .321 | .267 | .162 | .099 | .087 | .063 | .049 | .062 | .047 | .042 |  |  |  |  |  |  |  |  |  |  |  |  |
| SD, seed 2 | .679 | .412 | .203 | .141 | .121 | .089 | .076 | .079 | .061 | .054 |  |  |  |  |  |  |  |  |  |  |  |  |
| the block, seed 1 |  |  |  |  |  |  |  |  | .234 | .251 | .296 | .220 | .224 | .191 | .182 | .180 | .158 | .158 | .157 | .159 | .141 | .119 |
| the block, seed 2 |  |  |  |  |  |  |  |  | .167 | .163 | .150 | .149 | .136 | .125 | .116 | .114 | .120 | .095 | .106 | .108 | .092 | .084 |

- The share lost by tick 16 falls through the block's second 60,000 ticks (from .251 and .163 to .119 and .084). At its end it is still over SD's at 60,000 ticks (.042 and .054).

Through the second block:

| Arm | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|
| SD | .469 | .448 | .450 | .447 | .472 | .432 | .458 | .418 |
| the block | .501 | .538 | .443 | .511 | .458 | .511 | .513 | .559 |

- Of the food discs that keep their course and are held at tick 8, the block keeps about as many to tick 16 as SD does (higher on six of the eight, lower on two). On these discs the block's second block costs it no more than SD's next eight steps cost SD.

## 9. Beside the readings

**At equal ticks** the block is behind SD as a mean of the four exams, in this experiment's run and in vm-00154's. On seed 2 at 60,000 ticks in this run it is behind by little, and not on every exam:

| The block's run | Checkpoint | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 | The mean of the four exams, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| this experiment's | 55,000 | −.082 | −.049 | −.088 | −.100 | −.074 | −.070 | −.090 | −.076 | −.083 | −.074 |
| this experiment's | 60,000 | −.119 | +.008 | −.127 | −.014 | −.105 | −.104 | −.102 | −.031 | −.113 | −.035 |
| vm-00154's | 55,000 | −.018 | −.088 | −.070 | −.090 | −.100 | −.129 | −.092 | −.100 | −.070 | −.102 |
| vm-00154's | 60,000 | −.092 | −.025 | −.068 | −.043 | −.123 | −.150 | −.104 | −.064 | −.097 | −.071 |

**Two runs of one life.** The new lives' first 60,000 ticks are vm-00154's block lives run again:

| Checkpoint | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 | The mean of the four exams, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|
| 55,000 | −.064 | +.039 | −.018 | −.010 | +.025 | +.059 | +.002 | +.023 | −.014 | +.028 |
| 60,000 | −.027 | +.033 | −.059 | +.029 | +.018 | +.047 | +.002 | +.033 | −.017 | +.036 |
| the largest distance on one exam, and the mean distance | .064 | .031 | | | | | | | | |

- On one exam two runs differ by up to .064; as a mean of the four exams by .014 to .036. Seed 2's new run is the higher one at both checkpoints, seed 1's the lower.

**The poison discs** (no rule was set for them):

| Life | 15k | 20k | 25k | 30k | 35k | 40k | 45k | 50k | 55k | 60k | 65k | 70k | 75k | 80k | 85k | 90k | 95k | 100k | 105k | 110k | 115k | 120k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SD, seed 1 | .205 | .281 | .326 | .459 | .471 | .507 | .615 | .576 | .645 | .622 |  |  |  |  |  |  |  |  |  |  |  |  |
| SD, seed 2 | .073 | .196 | .261 | .319 | .379 | .422 | .403 | .491 | .548 | .548 |  |  |  |  |  |  |  |  |  |  |  |  |
| the block, seed 1 |  |  |  |  |  |  |  |  | .653 | .656 | .653 | .683 | .695 | .703 | .712 | .708 | .735 | .741 | .741 | .762 | .746 | .771 |
| the block, seed 2 |  |  |  |  |  |  |  |  | .661 | .687 | .668 | .721 | .723 | .726 | .741 | .752 | .750 | .766 | .770 | .782 | .781 | .789 |

| Exam | Dreamed tick 8: a straight line through the last two frames | The block, 110,000 to 120,000 ticks | SD, 50,000 to 60,000 ticks | Dreamed tick 16: a straight line | The block | SD |
|---|---|---|---|---|---|---|
| work | .750 | .769 and .800 | .604 and .538 | .369 | .345 and .415 | .214 and .137 |
| spare3001 | .764 | .762 and .786 | .628 and .550 | .385 | .340 and .406 | .217 and .138 |
| spare3002 | .768 | .759 and .772 | .606 and .520 | .389 | .365 and .378 | .206 and .153 |
| spare3003 | .713 | .748 and .777 | .619 and .508 | .352 | .382 and .414 | .221 and .138 |

- **The block is higher on poison at equal ticks too** (at 60,000 ticks: .656 and .687 against .622 and .548), on seed 1 by little.
- SD's seed 2 is under its seed 1 on poison at every checkpoint. On seed 2 part of the block's lead is that.
- At its last three checkpoints the block is at the poison's straight line at tick 8 or over it in sum: over on six of the eight, under by .001 and .008 on the other two. SD is .094 to .247 under it. By course it is as with the food: under the line on straight flights, over it where discs turn.

**Other numbers at the two arms' ends:**

| Number | SD | The block |
|---|---|---|
| Food held at dreamed tick 8 | .631 and .586 | .666 and .695 |
| Food held at dreamed tick 16 | .225 and .193 | .205 and .270 |
| Food at dreamed tick 8, the centre rule | .625 and .592 | .670 and .695 |
| Poison held at dreamed tick 8 | .633 and .570 | .777 and .797 |
| Poison held at dreamed tick 16 | .234 and .160 | .352 and .416 |
| Food not found at dreamed tick 16 | .047 and .072 | .107 and .080 |
| The radius a food disc is painted at, as a share of its own, dreamed tick 8 | 1.029 and 1.024 | 1.012 and 1.011 |
| Next-frame skill, the whole frame | .591 and .572 | .577 and .585 |
| The dream's error as a share of holding the last frame still, dreamed tick 8 | .265 and .273 | .260 and .228 |
| The same at dreamed tick 16 | .434 and .452 | .405 and .364 |

**What needs no net:**

| Exam | Food, dreamed tick 8 | Food, dreamed tick 16 | Poison, dreamed tick 8 | Poison, dreamed tick 16 |
|---|---|---|---|---|
| work | .635 | .297 | .750 | .369 |
| spare3001 | .570 | .246 | .764 | .385 |
| spare3002 | .602 | .246 | .768 | .389 |
| spare3003 | .625 | .246 | .713 | .352 |

### Against what I expected

- **Ahead at tick 8 by .03 to .08 with a tick of SD counted as 2:** seed 1 is in that range (.049), seed 2 over it (.096).
- **Less, or not told apart, at the lowest cost measured:** right, but not as I meant it. I expected the cost alone on a card to be the low one. It is the high one (2.9 and 4.1); the low ones are those of a full card, and there it is not told apart or on the edge.
- **Still improving past 60,000 ticks but more slowly:** yes; seed 1 no longer after 100,000.
- **SD still ahead where discs turn:** no. At equal time, counted as 2, the two are not told apart where food discs turn.

## 10. Added after the report's reading

These tables were made on the reader's findings and are placed where they belong above: the card's busy time, the card full and vm-00154's lives as they ran (section 5); the verdict by the count, the other ways to read the verdict at 2, the worlds drawn again, each arm at its end and the rule to the letter (section 6); the end of the block's life, the margins over the line and the line by the course of the disc (section 7). The tables the reader verified are unchanged.

## 11. The independent reading

The report and its scripts were read by an independent reader: a fresh agent with no part in the work, which wrote its own code from the stored scores and ran a timing probe of its own. There was no new code in the lives, so there was no code reading.

**Counted again by the reader and found right:** the cost table and the long lives' speeds; every cell of the verdict table; the pair tables and the means of the pairs by the four measures; reading 2 with both life tables; the straight line for food and poison (also against a line through the true places, and with the line read to whole pixels: no change); the discs not found, by cost, by dreamed tick and through the lives; "no jump at the join" (on lost discs, on held ones and on the mean distance); the course tables and "kept through the second block"; equal ticks, the two runs of one life, the poison through the lives, the ends; one fingerprint for every exam.

**What it found wrong in the first form of this report, and what was done:**

- **The headline "yes: given the same time, the block dreams new discs better than SD" was too strong,** in three ways.
  - The costs 4.1 and 2.9 are of one life alone on a card, with the card mostly idle under SD. With the card full the cost is lower. Counted again here with lives of this experiment's own command: the card's busy time, and the cost with 2 and with 4 lives of one arm on a card (section 5).
  - Near a count of 2 "ahead" hangs on .006 on seed 1. Counted again: the verdict at every count, the block a checkpoint earlier and later, other distances than 2 px, the exams' worlds drawn again (section 6). My numbers agree with the reader's.
  - "Far ahead at the measured costs" was shown only against SD early in its life. Counted again: each arm at its end, and the plan's rule to the letter (section 6).
  - The headline and section 1 were rewritten.
- **"Over the straight line at tick 8" was true in sum and misleading:** all of it comes from the discs that turn, where the line fails. Counted again by the course of the disc (section 7).
- **"It has not levelled off" was wrong for seed 1,** level since 100,000 ticks. Corrected (section 7).
- **Smaller things, each corrected:** the block reaches SD's best checkpoint on seed 2 at 90,000 ticks, not 75,000; "behind at equal ticks" is not so on every exam on seed 2; the block's lives see 72 to 122 food discs over the six pairs, not "122"; seed 2's life shared its card for five minutes with scoring; two margins were subtracted from rounded cells; "S, the block and the block without blanks cost about the same" is wrong on the RTX 3090; vm-00154's lives as they ran give 1.15 to 3.7 by stretch, not "1.7 to 2.1".
- **The section Next was rewritten:** the life of 240,000 ticks is no longer proposed; SD past 60,000 ticks and a cheaper SD are; the block is proposed only where one life has a card to itself.

**Not counted again by me:** the reader's count of launches of work a tick and its probe with windows of 32 in a step (quoted in section 5).

**Not read by the reader:** the film and `video155.py`; `build155.py`, `prose155.py` and `images155.py` line by line; `check155.py`. No checkpoint was scored again.

**The rewritten report, `after155.py` and its tables were not read again.**

## 12. Limits

- **Two seeds, one run each.** SD's lives are single runs from vm-00154. Near a count of 2 seed 1's lead is no larger than what two runs of one life differ by.
- **The cost of a tick is of this code on this machine, and it is not one number.** It runs from 1.9 with the card full to 4.1 for one life alone on the faster card. Where one CPU core is the limit, a faster SD is a matter of code. A cheaper form of SD (fewer dreamed steps) and SD with larger steps were not tried.
- **At the costs of one life alone the pairs reach SD's first 40,000 ticks.** Against SD's end only the block's last checkpoints can be set, with less time than the block is due.
- **SD past 60,000 ticks was not run.** Nothing here says how the two compare at larger budgets.
- **The block's longer life sees more discs:** 72 to 122 food discs against SD's 37 to 62 in the six pairs counted as 2. That is part of what its cheaper tick buys, and it was said in the plan.
- **One world, one model.** The disc world with variety and the frame-code transformer. The universal model was not run, and its cost of a tick is not this code's.
- **The exam dreams 16 ticks.** The film shows 32; past tick 16 every dream drifts, and no count was made there.
- **The rule is on food discs within 2 px.** At 2 the verdict depends on the 2. The poison, the centre rule and the discs lost outright stand beside it without rules.

## 13. Cost

- The two lives: 40 minutes on the RTX 4090 and 59 on the RTX 3090.
- The timing runs: about 10 minutes a card alone; 17 and 25 minutes with the cards full.
- Scoring: about 11 minutes for the two lives (14 checkpoints on four exams each), and 5 for SD's first half on the spares.

## 14. Next (each needs the owner's word)

1. **Use the block where one life has a card to itself** (a pilot, a single long life): there it reaches SD's level of 60,000 ticks in about a third to six tenths of SD's time. For runs that fill the cards the two are near level, and SD loses fewer discs outright.
2. **Why the block loses discs outright.** It starts inside the first block. A look with the checkpoints at hand (which discs go: small ones, ones near another disc, ones that turn), no new lives.
3. **A block taught on its own fed-back block** (from vm-00154's list). It is aimed at tick 16, where the block is under the straight line and not ahead of SD's end.
4. **The opponents that were not run:** SD for 120,000 ticks (is it still rising, and does it stay ahead at equal ticks?), and a cheaper SD (4 dreamed steps in place of 8) at equal time.
5. **The block in the universal model.** The frame-code model is a stand-in. What a tick costs there has to be measured in that code; it needs new code in the C++/CUDA model.

A block life of 240,000 ticks is not proposed: seed 1 has levelled off, and the question of this experiment does not need it.

Still open from before: the disc world with variety as the standard watched world; `tasks/00167-an-eye-that-moves.md`; the other items of vm-00154's list.

## Appendix: the pairs in full

| SD at | The block at | work: SD | the block | spare3001: SD | the block | spare3002: SD | the block | spare3003: SD | the block |
|---|---|---|---|---|---|---|---|---|---|
| 35,000 | 70,000 | .494 and .477 | .570 and .605 | .475 and .439 | .539 and .586 | .525 and .469 | .518 and .570 | .480 and .441 | .549 and .605 |
| 40,000 | 80,000 | .516 and .541 | .639 and .621 | .525 and .510 | .574 and .613 | .527 and .529 | .566 and .584 | .514 and .514 | .570 and .621 |
| 45,000 | 90,000 | .545 and .521 | .619 and .670 | .553 and .555 | .562 and .648 | .547 and .490 | .592 and .627 | .559 and .502 | .568 and .639 |
| 50,000 | 100,000 | .553 and .568 | .623 and .664 | .586 and .562 | .611 and .658 | .588 and .551 | .619 and .645 | .570 and .553 | .652 and .645 |
| 55,000 | 110,000 | .592 and .600 | .680 and .648 | .576 and .625 | .633 and .662 | .588 and .621 | .617 and .656 | .590 and .621 | .648 and .670 |
| 60,000 | 120,000 | .631 and .586 | .666 and .695 | .596 and .578 | .607 and .689 | .605 and .654 | .641 and .695 | .590 and .605 | .635 and .693 |

| SD at | The block at | work: SD | the block | spare3001: SD | the block | spare3002: SD | the block | spare3003: SD | the block |
|---|---|---|---|---|---|---|---|---|---|
| 35,000 | 70,000 | .131 and .111 | .170 and .176 | .139 and .123 | .141 and .184 | .133 and .105 | .137 and .207 | .121 and .107 | .170 and .191 |
| 40,000 | 80,000 | .156 and .160 | .221 and .238 | .127 and .139 | .180 and .193 | .164 and .152 | .174 and .170 | .115 and .141 | .178 and .207 |
| 45,000 | 90,000 | .199 and .125 | .221 and .242 | .156 and .176 | .162 and .209 | .180 and .139 | .160 and .211 | .164 and .146 | .156 and .230 |
| 50,000 | 100,000 | .180 and .189 | .229 and .270 | .189 and .172 | .174 and .252 | .180 and .158 | .207 and .215 | .193 and .168 | .193 and .219 |
| 55,000 | 110,000 | .203 and .238 | .240 and .268 | .186 and .205 | .201 and .207 | .217 and .195 | .197 and .238 | .213 and .176 | .180 and .238 |
| 60,000 | 120,000 | .225 and .193 | .205 and .270 | .217 and .191 | .203 and .248 | .221 and .209 | .225 and .254 | .178 and .152 | .225 and .236 |

| SD at | The block at | work: SD | the block | spare3001: SD | the block | spare3002: SD | the block | spare3003: SD | the block |
|---|---|---|---|---|---|---|---|---|---|
| 20,000 | 55,000 | .285 and .268 | .510 and .551 | .273 and .232 | .488 and .525 | .270 and .275 | .514 and .551 | .289 and .246 | .500 and .545 |
| 25,000 | 70,000 | .320 and .336 | .570 and .605 | .342 and .336 | .539 and .586 | .355 and .352 | .518 and .570 | .320 and .350 | .549 and .605 |
| 30,000 | 85,000 | .461 and .314 | .611 and .617 | .443 and .330 | .545 and .611 | .469 and .346 | .582 and .609 | .463 and .299 | .568 and .625 |
| 35,000 | 100,000 | .494 and .477 | .623 and .664 | .475 and .439 | .611 and .658 | .525 and .469 | .619 and .645 | .480 and .441 | .652 and .645 |
| 40,000 | 110,000 | .516 and .541 | .680 and .648 | .525 and .510 | .633 and .662 | .527 and .529 | .617 and .656 | .514 and .514 | .648 and .670 |

| SD at | The block at | work: SD | the block | spare3001: SD | the block | spare3002: SD | the block | spare3003: SD | the block |
|---|---|---|---|---|---|---|---|---|---|
| 20,000 | 55,000 | .062 and .047 | .143 and .150 | .059 and .053 | .109 and .127 | .053 and .037 | .148 and .170 | .062 and .039 | .117 and .174 |
| 25,000 | 70,000 | .066 and .084 | .170 and .176 | .088 and .078 | .141 and .184 | .064 and .080 | .137 and .207 | .053 and .098 | .170 and .191 |
| 30,000 | 85,000 | .135 and .059 | .213 and .223 | .127 and .053 | .170 and .168 | .111 and .057 | .191 and .191 | .156 and .072 | .145 and .191 |
| 35,000 | 100,000 | .131 and .111 | .229 and .270 | .139 and .123 | .174 and .252 | .133 and .105 | .207 and .215 | .121 and .107 | .193 and .219 |
| 40,000 | 110,000 | .156 and .160 | .240 and .268 | .127 and .139 | .201 and .207 | .164 and .152 | .197 and .238 | .115 and .141 | .180 and .238 |

| SD at | The block at | work: SD | the block | spare3001: SD | the block | spare3002: SD | the block | spare3003: SD | the block |
|---|---|---|---|---|---|---|---|---|---|
| 15,000 | 60,000 | .215 and .148 | .512 and .594 | .236 and .182 | .469 and .564 | .219 and .168 | .500 and .551 | .191 and .129 | .488 and .574 |
| 20,000 | 80,000 | .285 and .268 | .639 and .621 | .273 and .232 | .574 and .613 | .270 and .275 | .566 and .584 | .289 and .246 | .570 and .621 |
| 25,000 | 100,000 | .320 and .336 | .623 and .664 | .342 and .336 | .611 and .658 | .355 and .352 | .619 and .645 | .320 and .350 | .652 and .645 |
| 30,000 | 120,000 | .461 and .314 | .666 and .695 | .443 and .330 | .607 and .689 | .469 and .346 | .641 and .695 | .463 and .299 | .635 and .693 |

| SD at | The block at | work: SD | the block | spare3001: SD | the block | spare3002: SD | the block | spare3003: SD | the block |
|---|---|---|---|---|---|---|---|---|---|
| 15,000 | 60,000 | .041 and .023 | .156 and .146 | .043 and .014 | .115 and .184 | .033 and .020 | .121 and .160 | .037 and .016 | .133 and .148 |
| 20,000 | 80,000 | .062 and .047 | .221 and .238 | .059 and .053 | .180 and .193 | .053 and .037 | .174 and .170 | .062 and .039 | .178 and .207 |
| 25,000 | 100,000 | .066 and .084 | .229 and .270 | .088 and .078 | .174 and .252 | .064 and .080 | .207 and .215 | .053 and .098 | .193 and .219 |
| 30,000 | 120,000 | .135 and .059 | .205 and .270 | .127 and .053 | .203 and .248 | .111 and .057 | .225 and .254 | .156 and .072 | .225 and .236 |

| Counted as | Dreamed tick | SD at | The block at | work, seed 1 | seed 2 | spare3001, seed 1 | seed 2 | spare3002, seed 1 | seed 2 | spare3003, seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 8 | 35,000 | 70,000 | +.076 | +.129 | +.064 | +.146 | −.008 | +.102 | +.068 | +.164 |
| 2 | 8 | 40,000 | 80,000 | +.123 | +.080 | +.049 | +.104 | +.039 | +.055 | +.057 | +.107 |
| 2 | 8 | 45,000 | 90,000 | +.074 | +.148 | +.010 | +.094 | +.045 | +.137 | +.010 | +.137 |
| 2 | 8 | 50,000 | 100,000 | +.070 | +.096 | +.025 | +.096 | +.031 | +.094 | +.082 | +.092 |
| 2 | 8 | 55,000 | 110,000 | +.088 | +.049 | +.057 | +.037 | +.029 | +.035 | +.059 | +.049 |
| 2 | 8 | 60,000 | 120,000 | +.035 | +.109 | +.012 | +.111 | +.035 | +.041 | +.045 | +.088 |
| 2 | 8 | **the mean of the pairs** | | +.078 | +.102 | +.036 | +.098 | +.029 | +.077 | +.053 | +.106 |
| 2 | 16 | 35,000 | 70,000 | +.039 | +.064 | +.002 | +.061 | +.004 | +.102 | +.049 | +.084 |
| 2 | 16 | 40,000 | 80,000 | +.064 | +.078 | +.053 | +.055 | +.010 | +.018 | +.062 | +.066 |
| 2 | 16 | 45,000 | 90,000 | +.021 | +.117 | +.006 | +.033 | −.020 | +.072 | −.008 | +.084 |
| 2 | 16 | 50,000 | 100,000 | +.049 | +.080 | −.016 | +.080 | +.027 | +.057 | +.000 | +.051 |
| 2 | 16 | 55,000 | 110,000 | +.037 | +.029 | +.016 | +.002 | −.020 | +.043 | −.033 | +.062 |
| 2 | 16 | 60,000 | 120,000 | −.020 | +.076 | −.014 | +.057 | +.004 | +.045 | +.047 | +.084 |
| 2 | 16 | **the mean of the pairs** | | +.032 | +.074 | +.008 | +.048 | +.001 | +.056 | +.020 | +.072 |
| 2.9 | 8 | 20,000 | 55,000 | +.225 | +.283 | +.215 | +.293 | +.244 | +.275 | +.211 | +.299 |
| 2.9 | 8 | 25,000 | 70,000 | +.250 | +.270 | +.197 | +.250 | +.162 | +.219 | +.229 | +.256 |
| 2.9 | 8 | 30,000 | 85,000 | +.150 | +.303 | +.102 | +.281 | +.113 | +.264 | +.105 | +.326 |
| 2.9 | 8 | 35,000 | 100,000 | +.129 | +.188 | +.137 | +.219 | +.094 | +.176 | +.172 | +.203 |
| 2.9 | 8 | 40,000 | 110,000 | +.164 | +.107 | +.107 | +.152 | +.090 | +.127 | +.135 | +.156 |
| 2.9 | 8 | **the mean of the pairs** | | +.184 | +.230 | +.152 | +.239 | +.141 | +.212 | +.170 | +.248 |
| 2.9 | 16 | 20,000 | 55,000 | +.080 | +.104 | +.051 | +.074 | +.096 | +.133 | +.055 | +.135 |
| 2.9 | 16 | 25,000 | 70,000 | +.104 | +.092 | +.053 | +.105 | +.072 | +.127 | +.117 | +.094 |
| 2.9 | 16 | 30,000 | 85,000 | +.078 | +.164 | +.043 | +.115 | +.080 | +.135 | −.012 | +.119 |
| 2.9 | 16 | 35,000 | 100,000 | +.098 | +.158 | +.035 | +.129 | +.074 | +.109 | +.072 | +.111 |
| 2.9 | 16 | 40,000 | 110,000 | +.084 | +.107 | +.074 | +.068 | +.033 | +.086 | +.064 | +.098 |
| 2.9 | 16 | **the mean of the pairs** | | +.089 | +.125 | +.051 | +.098 | +.071 | +.118 | +.059 | +.111 |
| 4.1 | 8 | 15,000 | 60,000 | +.297 | +.445 | +.232 | +.383 | +.281 | +.383 | +.297 | +.445 |
| 4.1 | 8 | 20,000 | 80,000 | +.354 | +.354 | +.301 | +.381 | +.297 | +.309 | +.281 | +.375 |
| 4.1 | 8 | 25,000 | 100,000 | +.303 | +.328 | +.270 | +.322 | +.264 | +.293 | +.332 | +.295 |
| 4.1 | 8 | 30,000 | 120,000 | +.205 | +.381 | +.164 | +.359 | +.172 | +.350 | +.172 | +.395 |
| 4.1 | 8 | **the mean of the pairs** | | +.290 | +.377 | +.242 | +.361 | +.253 | +.333 | +.271 | +.377 |
| 4.1 | 16 | 15,000 | 60,000 | +.115 | +.123 | +.072 | +.170 | +.088 | +.141 | +.096 | +.133 |
| 4.1 | 16 | 20,000 | 80,000 | +.158 | +.191 | +.121 | +.141 | +.121 | +.133 | +.115 | +.168 |
| 4.1 | 16 | 25,000 | 100,000 | +.162 | +.186 | +.086 | +.174 | +.143 | +.135 | +.141 | +.121 |
| 4.1 | 16 | 30,000 | 120,000 | +.070 | +.211 | +.076 | +.195 | +.113 | +.197 | +.068 | +.164 |
| 4.1 | 16 | **the mean of the pairs** | | +.126 | +.178 | +.089 | +.170 | +.116 | +.151 | +.105 | +.146 |

## Reproduce

```bash
make timing CARD=1 ; make timing CARD=0     # the cost of a tick: nothing else on the card
make full CARD=1 ; make full CARD=0         # the same with 2 and with 4 lives of one arm on the card
make util                                   # how busy each card is during a life
make life SEED=1 CARD=1 ; make life SEED=2 CARD=0
make score SEED=1 ; make score SEED=2       # the new lives on the four exams
make sd                                     # SD's first half on the spare exams (the rest is vm-00154's)
make tables ; make images ; make video
```

The scripts of the tables are in `exp_00155/scratch/`: `tables155.py` (every table the reader verified), `check155.py` (the same numbers counted again by other code), `after155.py` (the readings made on the reader's findings), `build155.py`, `prose155.py`, `images155.py`, `video155.py`, `full.sh`, `util.sh`. SD's lives and their other scores are in `exp_00154/`.
