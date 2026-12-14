# Task 00169: The Block Against the Step-by-Step Dreamer at Equal Time (experiment vm-00155)

**Date:** 2026-12-14
**Status:** Complete (2026-12-14; the owner's word 2026-12-14, to my list of what to do after vm-00154: "#2 lets do 120k ticks"). Report: [`../00155-block-at-equal-time/README.md`](../00155-block-at-equal-time/README.md).

## Context

vm-00154 (the owner's idea: a model that paints 8 frames in one pass) ended with two statements about the block (BW) and our best step-by-step dreamer (SD, the same model also taught on its own dreamed steps):

- At equal ticks the block is behind SD on every exam (new food discs held at dreamed tick 8: .501 and .506 against .555 and .549).
- At equal time it is ahead, because a tick of SD's life costs more: on the first exam SD at 30,000 ticks holds .461 and .314 where the block at 60,000 holds .539 and .561.

The second statement is weak. It was found by the report's reader after the lives, it rests on one exam and single checkpoints, and the cost of a tick was read off logs of lives that shared their cards with different company (1.7 to 2.1). The owner chose to make it firm: a block life of twice the length, against SD's 60,000 ticks.

## What is run

No new code runs in a life: `dev/latent_wm.py` as tagged in `exp/vm-00154`.

1. **The cost of a tick, measured.** S, SD, BW and R, each alone on the RTX 4090, 4,000 ticks of a life in the same world. The cost is the time of ticks 2,001 to 4,000 (from the life's own log). ρ is SD's time a tick over BW's. The same on the RTX 3090 when it is free.
2. **Two lives:** the block from blanks (`--tokens 16 --block 8 --wide 1`, the world with variety, `env.renew=500`), **120,000 ticks**, seeds 1 and 2, a checkpoint every 5,000 ticks, each alone on a card. Their first 60,000 ticks are vm-00154's BW lives again (the same seed, the same draws from memory), so the checkpoint at 60,000 ticks is also a second run of those lives.
3. **Scores,** as in vm-00154 (64 real ticks shown, 16 dreamed; every disc read by the project's measure and the centre rule; the model's own zero), on the four exams (the working exam and the spares 3001 to 3003):
   - the new lives at every checkpoint from 55,000 to 120,000 ticks;
   - SD's two lives of vm-00154 at 30,000 to 60,000 ticks (35,000 to 60,000 are scored; 30,000 is added on the spares).

## Readings, set before any new life

A pair is SD at T ticks and the block at the last checkpoint not after ρ x T. The six pairs are T = 35,000 to 60,000 (SD's six checkpoints of the second half). The number is the food held within 2 px at a dreamed tick, the mean over the six pairs. "Ahead" and "behind" as before: .03 or more on both seeds on at least three of the four exams; otherwise "not told apart".

1. **At equal time** (dreamed tick 8, and tick 16): the block against SD at the measured ρ. Beside it, each pair by itself, the verdict with any one pair left out, the last pair alone, the centre rule, and the same at ρ = 2 and at the lowest ρ measured on either card.
2. **Does the block go on improving past 60,000 ticks?** Its food held at tick 8 at 120,000 ticks less at 60,000 (each the mean of the four exams): "still improving" if .03 or more on both seeds. And against a straight line through the last two frames: on how many of the four exams its mean over the last three checkpoints (110,000 to 120,000) is at the line or over it.
3. **Where** (no rule; beside): discs that fly straight and discs that turn, food and poison, on all four exams; what is kept through the second block; where a disc is (within 2 px, 2 to 4, over 4, not found).

A check before anything is read: the new lives at 60,000 ticks against vm-00154's BW lives at 60,000 (the same seed run twice): what two runs differ by.

What I expect (written before any new life): the block ahead at equal time at tick 8 by .03 to .08 at ρ = 2, and less or "not told apart" at the lowest ρ; the block still improving past 60,000 ticks but more slowly; SD still ahead where discs turn.

What equal time means here, said beforehand: the block's life is twice as long in ticks, so it also sees twice as many discs (about 122 food discs against 62). That is part of what its cheaper tick buys.

A look: two seeds, one run each.

## The cost as measured, and what it does to reading 1 (2026-12-14, 03:35; one new life at tick 20,000, the other just started, nothing scored)

Alone on the RTX 4090, over ticks 2,001 to 4,000: S 51.0 ticks a second, the block 49.4, R 50.0, SD 12.0. **ρ = 4.1,** not the 1.7 to 2.1 of vm-00154's shared cards (four lives to a card slow the cheap lives far more than SD).

The plan's six pairs (SD at 35,000 to 60,000 ticks) would at ρ = 4.1 need a block life of 240,000 ticks. The lives ordered are 120,000 ticks, the length for ρ = 2. So reading 1 is made in two forms, both with the rule as set:

- **At ρ = 2** (the cost ratio with four lives to a card; the pairs the 120,000 ticks were ordered for): SD at 35,000 to 60,000 ticks against the block at 70,000 to 120,000. With the cost as measured alone this gives the block half the time it is due, so it is the careful side for the block.
- **At the measured ρ = 4.1,** on the pairs the lives allow: SD at 15,000, 20,000, 25,000 and 30,000 ticks against the block at 60,000, 80,000, 100,000 and 120,000 (four pairs; SD's checkpoints of its first half, which are scored on the spare exams for this).

What cannot be read: SD's second half against the block at four times the ticks. A block life of 240,000 ticks would be needed; it is a proposal for after.

## The cost on the second card (2026-12-14, 04:31; measured while the new lives were being scored, before any of their scores was read)

Alone on the RTX 3090: S 34.0 ticks a second, the block 34.7, R 41.5, SD 12.1. **ρ = 2.9** there. It is the lowest ρ measured on either card, which the readings above ask for. Its pairs by the rule as set (SD at T beside the block at its last checkpoint not after ρ x T, where the block's life reaches that far and the checkpoint is scored): SD at 20,000, 25,000, 30,000, 35,000 and 40,000 ticks against the block at 55,000, 70,000, 85,000, 100,000 and 110,000. So reading 1 has three forms: a tick of SD counted as 2, as 2.9 and as 4.1.

Added to the tables after the scores were read, without a rule: the pairs as a mean of the four exams, the discs not found at all (through the lives, by the tick of the dream, and in the table of where a disc is), the poison discs through the lives and against a straight line, the block against SD at equal ticks, and the block's ticks to SD's level.

## After the report's independent reading (2026-12-14, 05:31)

The reader found the tables right and the first headline too strong. Counted again on its findings, in `exp_00155/scratch/after155.py`: the card's busy time during a life and the cost of a tick with 2 and with 4 lives of one arm on a card (`make util`, `make full`: new timing lives of 1,500 and 3,000 ticks, no new arm); reading 1 at every count from 1 to 4.5; the verdict at 2 with the block one checkpoint earlier and later, within other distances than 2 px and with the exams' worlds drawn again; each arm at its end; the rule to the letter; the straight line by the course of the disc. The rule and the pairs of the plan are unchanged.

## Deliverables

`00155-block-at-equal-time/` (README, Makefile, images); no new code in `dev/`; the scratch scripts in `exp_00155/scratch/`; one independent reading (of the report and its scripts: there is no new code in the lives); a picture of both arms against time; the docs.
