# Task 00157: The Transformer in a Slowed World, Run Long: Does It Keep Learning? (experiment vm-00144)

**Date:** 2026-12-01
**Status:** Complete, tagged `exp/vm-00144` (2026-12-02; the owner's word of 2026-12-01 to my proposal at the end of vm-00143: "yes to both and we need to understand if transformer keep learning or there is a plateu happening"; the report: `../00144-slow-transformer-plateau/README.md`)

## Context

The owner's time model: one tick is about 1 ms, so the worlds move far slower per tick. The dial's first step (the disc world slowed 4 times) is now mapped in the CNN that sees: a window of 16 consecutive ticks and a life of 240,000 ticks dream the exam's food as a window of 32 does (8.25 dreamed ticks against 8.33), and the windows part only after about 120,000 ticks (vm-00142, vm-00143).

The universal model has not been run long in a slowed world. vm-00141's transformer lives were 60,000 ticks: with its window of 8 ticks it held the exam's food for 2 dreamed ticks and with a window of 32 for 4 (not slowed: 5), both still young, and the window of 32 ran 9.4 times slower. A window of 16 ran 2.6 times slower than 8 (vm-00139, not slowed).

I proposed: "the transformer in the 4x-slower world with a window of 16 ticks: no new code, a little over 3 hours for a 240k-tick life alone on the 4090. It tells us whether the universal model's dream mends at half the cost of the 32-tick window." The owner: "yes to both and we need to understand if transformer keep learning or there is a plateu happening". So the life is read first for that: by its ticks, does it keep learning, or does it level off, and where.

## What is run

No new code. The one watching transformer (`configs/W1_discs.json`), the disc world slowed 4 times (`env.slow = 4`), seed 1, 240,000 ticks, `online.pred_score = 1` (its picture of every frame before it learns from it, scored in the log).

| Life | Options | Window | Card | Whose |
|---|---|---|---|---|
| OD4Mx | `--set model.ctx=16` | 16 ticks | the RTX 4090, alone | the owner's word |
| OD4x | | 8 ticks (vm-00141's OD4 run long) | the RTX 3090 | mine |

**Why a second life (mine).** Without a life of the same length and the window of 8 ticks, whatever the window of 16 does cannot be told from what a longer life does: vm-00141's two transformer lives slowed 4 times were both 60,000 ticks, and in the CNN the windows parted only after 120,000. It runs on the other card and costs no time.

**Scored** on the RTX 3090, one scoring job at a time (a scoring job beside a life halves the life's speed, so none runs on the RTX 4090 while OD4Mx lives): every checkpoint of both lives (10,000 ticks apart: 24 each) on the exam of the world slowed 4 times, the sharp dream, 16 dreamed ticks of the world not slowed, the parts regular, course and drift (`wm_measures.py score --chunk 16` for the window of 16). After the lives end: their own world (64 starts) dreamed by the checkpoints at 60,000, 120,000, 180,000 and 240,000 ticks.

Counted on the files (scratch, as vm-00143): the exam's food by the size of the disc (vm-00143 found the CNN's windows to differ on the discs smaller than the life's own); the life's own picture of its next tick by stretches of 10,000 ticks (`pred_err` against `pred_copy` in the log).

## Readings, set before any life

**The owner's question: does it keep learning, or is there a plateau?** Read for each life, and separately for what the life has never seen (the exam) and what it lives in (its own world), because vm-00122 found the two to part in the world not slowed (what a life knows kept improving to 200,000 ticks; on new discs nothing moved after 60,000).

The numbers read, each by checkpoint:

- on the exam: the food held at dreamed tick 8 (the share of the discs within 2 px; the finest of them), the ticks the food is held for, its pace (share of the true way gone) and heading; the same for the poison; next-frame skill;
- on the life's own world: the picture of the next tick while it lives (grey levels a pixel against copying the last frame), by stretches of 10,000 ticks.

For each number, with the checkpoints' own spread as the yardstick (the standard error of a mean of six, the two stretches taken as independent):

- **Still learning at its end:** the last six checkpoints (190,000 to 240,000 ticks) are better than the six before (130,000 to 180,000) by more than two standard errors.
- **A plateau:** they are not, and the six before are not better than the six before them (70,000 to 120,000) by more than two standard errors either: level over the second half. The report then names the level and the stretch from which it holds.
- **Slowing:** the third quarter is better than the second by more than two standard errors and the last is not better than the third: it has levelled off within the second half, and the level is the last quarter's.
- **Getting worse:** the last six are worse than the six before by more than two standard errors.
- Beside these: a straight line through the 12 checkpoints of the second half (its slope for 100,000 ticks with its standard error), and the means by stretches of 30,000 ticks.

**The verdict for the owner** is given on the exam's food held at dreamed tick 8 and its ticks held, for OD4Mx; the other numbers and the other life are told beside it. If the life is still learning at its end, the report says that its level is not seen and what a longer life would cost; nothing longer is started without the owner's word.

**The window:** OD4Mx less OD4x at the same checkpoints over the second half (the mean difference with its standard error checkpoint by checkpoint, and taking the lives as independent).

**The levels beside it** (one seed each): the CNN with 16 frames slowed 4 times holds the food for 8.25 ticks and at dreamed tick 8 in .554 of the cases; the transformer not slowed holds it for 5 ticks with the window of 8 (vm-00120's OD) and for 7 with the window of 16 (vm-00139's P16), at 60,000 ticks; a ruler through the last two frames holds it for 10.

## My expectations (written before any life)

- **OD4Mx at 60,000 ticks:** the food held for 2 to 4 ticks (vm-00141: 2 with the window of 8, 4 with 32).
- **It keeps improving on the exam through about 120,000 ticks and then levels off: a plateau or "slowing" by the readings above, two chances in three.** Still learning at its end: one in four.
- **Its level for the food: 4 to 6 ticks,** at dreamed tick 8 in .15 to .35 of the cases. That it reaches 7 ticks (the window of 16 not slowed): one chance in four. That it reaches the CNN's 8 ticks: one in ten.
- **OD4x (the window of 8): levels off at 2 to 4 ticks,** behind OD4Mx by a tick or more over the second half (two chances in three).
- **The life's own next tick keeps getting better to the end** in both lives (four chances in five), as vm-00122 found for what a life knows.
- I have been wrong about the slowed lives three times running (vm-00141, vm-00142, vm-00143), so these are loose.

## What it decides

- **A plateau well below the world not slowed** (the food 4 ticks or fewer): more ticks and a window of 16 do not mend the universal model's dream in a slow world as they mended the CNN's; the next step is what the CNN has and the transformer has not, or a dream that keeps a part of a pixel (vm-00141's list).
- **Still learning at 240,000 ticks:** the level is not seen; a longer life, or a faster model, is for the owner's word.
- **Level with the world not slowed** (7 ticks or more): one step of the dial is mended in the universal model at twice the window.

## Added on the way (2026-12-01, after the lives had ended)

- **Counts beside the plan's readings (mine):** the step by the exam's 16 worlds, the second half by ranks, curves with a level, the exam's food by the size of the disc, the shared drift, the two runs of the window of 8 (OD4x and vm-00141's OD4), one checkpoint scored on the other card.
- **After the independent reading** (the reader's findings, counted again; `exp_00144/scratch/after144.py`): a finer count of the ticks held, the slope inside the last quarter, the gains against each other, the larger discs less the smaller, the window's lead by quarters, the swing the three lives of seed 1 share, the transformer not slowed at three checkpoints; and OD4Mx's 12 checkpoints of the second half on two exams of other discs (spare seeds 3001 and 3002: the reader's dreams, scored again through the project's own scoring, `spare144.py`).

- **Videos** (the owner, 2026-12-02: "generate videos"): four in `exp_00144/videos/` (new discs with the two windows and vm-00143's CNN side by side; the life with 16 ticks at four ages; the lives' own discs; a dream of 800 ticks), by a scratch script with `wm_video.py`'s drawing.

## What came of it (2026-12-01)

- **The owner's question: no plateau was reached in 240,000 ticks.** By the reading set here ("still learning at its end") OD4Mx holds the exam's food at dreamed tick 8 in .347 of the cases in its last quarter against .289 in the third (.057 ± .023), and on two exams of other discs the step repeats (.085 ± .013 and .067 ± .023). The second number named here, the whole ticks held (5.83 against 5.17: 0.67 ± 0.24), is too coarse to carry it; a finer count agrees.
- **What the reading does not say:** whether the food still rose inside the last quarter (a slope of .037 ± .110 for 100,000 ticks; the poison's .138 ± .059), and where the life levels off (not seen).
- **OD4x:** still learning its food too, in even small steps (3.00 ticks at its end); behind OD4Mx by 2.83 ± 0.17 ticks over the second half.
- **The life's own next tick:** still learning in both lives.
- **By "What it decides":** "Still learning at 240,000 ticks: the level is not seen; a longer life, or a faster model, is for the owner's word." A life of 480,000 ticks is about 7 hours alone on the RTX 4090; it is a new life (a checkpoint holds the weights only).
- **My expectations:** right for OD4Mx at 60,000 ticks (3 ticks), for the window's lead and for the own next tick; wrong for the main one (I gave a plateau or a slowing two chances in three and "still learning" one in four).
- **Found by the independent reader:** the measurement and the verdict sound (their own dream loop gives the stored numbers back); one sentence wrong (the life with 16 ticks does hold the smaller discs for fewer ticks in its last quarter); the wording too strong in a dozen places; the checkpoints of the three lives of seed 1 swing together, so another seed says more than a second run. The report: `../00144-slow-transformer-plateau/README.md`.

## Deliverables

- `visual-motor-agent/00144-slow-transformer-plateau/`: `README.md` (the report), `Makefile` (lives, score, home, test), `images/`.
- The row in the topic README, the current state, `CLAUDE.md`, `ARCHITECTURE.md` section 15, the root tables.
- Outputs: `~/data/research/visual-motor-agent/exp_00144/`.

## Limits known beforehand

- One seed, one world, one run of each life; slowed 4 times only; two windows.
- The two lives run on different cards (lives on a card do not repeat bit for bit in any case).
- The checkpoints of a life are taken as independent samples, which they may not be; what two runs of a slowed transformer life differ by is not known (vm-00141's three checkpoints of one run are all there is).
- The transformer's memory holds 100,000 ticks (`online.replay`): from tick 100,000 on the oldest ticks go, and in a slowed world that is a quarter of the world time it holds not slowed.
- The exam's food discs under 9 px are smaller than this seed's own two (vm-00143): the exam mixes the dream with the meeting of other sizes; the split by size is reported.
- This plan is written before the lives start and is not committed before them (commits wait for the owner's word); a copy with its time on disk is kept beside the lives' logs (`exp_00144/plan_before_lives.md`).
