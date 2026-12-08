# vm-00146: Masked Attention, a Tube Through the Past

**Date:** 2026-12-07 (the lives), 2026-12-08 (the report)
**Status:** Complete (2026-12-08; two lives, one run each on one seed: a look, not a measurement). The code and the report each had an independent reading (sections 12 and 13); what the report's reader found was counted again and the report rewritten, and the rewritten parts were not read again.
**Source:** `exp/vm-00146` (code: `visual-motor-agent/dev/`; the lives ran with an earlier state of the code, see Reproduction)
**Outputs:** `~/data/research/visual-motor-agent/exp_00146/`
**Task plan:** [`../tasks/00159-attention-tube.md`](../tasks/00159-attention-tube.md)

## Goal

The one watching transformer is slow where the slowed world needs it long. With a window of 16 ticks it has 1,392 tokens a window and runs at 19 ticks a second alone on the RTX 4090 (vm-00144); a window 4 times longer ran 9.4 times slower (vm-00141); 480,000 ticks took 17.6 hours on the RTX 3090 (vm-00145). Every token attends to every earlier token of the window, so the cost grows with the square of the window.

The owner asked (2026-12-07) whether attention can be decentralised: several transformers on parts of the input and a third on a few chosen tokens, "some clever mechanism to mask tokens in QKV to break quadratic dependency", or parts that compete as in a brain. I answered that all three exist and that I would start with a mask, which needs no new module. The owner: "I've added second video card and rebooted - lets do masking".

Two questions, in two stages:

1. **Does the dream suffer** when a token may read, of earlier ticks, only a tube around the place it is about to predict?
2. **What is saved** when the masked pairs are not computed at all?

## In short

- **The mask.** `model.attn_tube = W`: a token reads its own tick as before and, of earlier ticks, only the body, the move and what lies within (W − 1) / 2 patches of the place it is about to predict (on average 26 of an earlier tick's 87 tokens with W = 3, 13 with W = 1). Two lives of 240,000 ticks in the disc world slowed 4 times, one run each on seed 1, beside two runs of the same life without a mask.
- **The dream is worse with the tube: by the rule set beforehand, in both lives.** Over the last 60,000 ticks the exam's new food discs are held at dreamed tick 8 in .304 (W = 3) and .263 (W = 1) of the cases, against .347 and .373 without a mask. With one patch the cost is firm: over the yardstick of .032 in every window of six checkpoints of the second half. With 3 x 3 it is about .05, with an uncertainty of the yardstick's order: over the yardstick in four of seven such windows. In ticks of life the 3 x 3 life is 30,000 to 50,000 ticks behind.
- **One patch is worse than 3 x 3 in the dream, most for the poison.** For the food the plan's rule reads no difference between the two tubes (.019 and .041 by the two stretches; the yardstick is .032). The poison is held at dreamed tick 8 in .094 of the cases with one patch, against .159 with 3 x 3 and .181 and .179 without a mask.
- **The next frame is level overall, and early the masked lives are ahead.** Next-frame skill on new discs is .420 and .447 over the second half against .420 and .443; inside the food discs' pixels it is a little lower (.801 and .807 against .820 and .836). In the first 60,000 ticks both masked lives are ahead of both runs without a mask at the next frame and in the dream, the 3 x 3 life by more than the yardstick.
- **What is lost: the pace of a dreamed disc, and food discs outright.** A dreamed food disc on its course is .45 px (W = 3) and .96 px (W = 1) further behind by dreamed tick 8, and the food is not found at all in .030 and .047 of the cases at that tick against .003 and .001. The heading in px a tick is no worse. Why is not known: a deficit of this size in the pace is also what a life without a mask shows 60,000 ticks earlier.
- **The frame's edge** (the world is a torus, the tube does not wrap): with W = 3 the poison's loss lies there, in this one run; for the food, which the plan's count named, no edge effect is read.
- **A mask belongs to the weights that lived with it** (added after the lives, no new life; one mask, six checkpoints): the run without a mask, dreamed through the tube of 3 x 3 patches, holds the food at dreamed tick 8 in .119 ± .007 of the cases (.347 as it lived), and the life that lived with that tube, dreamed without it, in .036 ± .005 (.304).
- **Computing only the allowed pairs gives the same model and saves little.** With W = 3 an update at the window of 16 ticks takes 38.4 ms against 39.1 with full attention, and 114.8 against 153.3 at 32 ticks; with W = 1 30.2 and 80.3. The card's memory about halves. The tube still reads every earlier tick, and a pair fetched by its slot costs 2 to 3.3 pairs of a matrix product. My expectation in the plan, 2 to 3 times, was wrong.
- **An update grows with the window, not with its square, when fewer earlier ticks are read** (`model.attn_ages`, mine): with the tube of 3 x 3 and the ticks 1, 2, 4, 8, ... back it takes 22.9 ms at 16 ticks, 47.6 at 32 and 102.8 at 64; with every token of those ticks, by the same kernels, 42.5, 99.0 and 230.4. No life has run with it.
- **A gain for every model:** the profile found one slow stage, the age key's gradient; with it replaced, full attention's update at 16 ticks went from 45.3 ms to 39.1.
- **Two independent readings.** Of the code: no wrong behaviour, and three tests that could not see what they were named for; they were sharpened. Of this report: the verdict and the timing stand; the account of what is lost and of the frame's edge said more than the files carry and was rewritten, and the discs lost outright were its find (section 13).

## What was run

### The mask

`model.attn_tube = W` (new; W odd; 0: off, the model unchanged). R = (W − 1) / 2.

The watching transformer (`configs/W1_discs.json`) sees a tick as 87 tokens: the body, the frame's 64 patches of 8 x 8 px row by row, 21 summary tokens (16 of a block of 2 x 2 patches, 4 of 4 x 4, 1 of the whole frame, each right after the last patch of its block), and the move. It predicts a frame token by token: **the token at slot k predicts the values of slot k + 1**, and the last token of a tick predicts the next tick's body. A window of 16 ticks is 1,392 tokens, and every token reads every token before it.

**The mask I had described to the owner does not fit this model.** I had said "the same tick, plus the same place at earlier ticks". With that mask the token that predicts a patch never sees that patch's own past, at any depth: from (tick t, slot k) only (tick t' ≤ t, slot j ≤ k) can be reached, and the patch it predicts is slot k + 1. So the mask is built around what a token predicts (found on reading the code, before the plan; told to the owner).

- **Its own tick: unchanged.** A token reads every token before it in its own tick.
- **Earlier ticks: a tube.** A token of slot q reads a token of slot k of an earlier tick only if
  - k is the body or the move (two tokens a tick that every token reads), or
  - what q predicts has no place in the frame (the move, the next tick's body): such a token reads everything, as before; or
  - the cells of k, or the cells of what k predicts, lie within R rows and columns of the cells of what q predicts. A patch's cells are its own; a summary's are its block's.
- No wrap at the frame's edge: the model does not know that a world is a torus.
- Refused with `attn_split`, `attn_win`, `uni_sum`, `sum_only`, `band_n`, `state`, `img_w`, and outside the universal model.

So of the past a token sees the place it is about to paint sharply (the W x W patches around it and the tokens that predicted them) and the rest of the frame only through the summaries whose block reaches that place. The whole-frame summary is read by every token.

![What a token reads of an earlier tick](images/tube.png)

*The token that is about to predict the patch in row 2, column 5 (outlined), and what it reads of each earlier tick. Blue: patches. Orange outlines: summary tokens, drawn as the block they sum up. Some of what it reads lies beside the place itself because that token predicted something there: the patch at row 3, column 5 is read with W = 1 because the token after it is the summary of the block of 2 x 2 patches that holds the place.*

**The table, counted** (`pairs146.py`, from the model's own table; 87 tokens a tick):

| | W = 1 | W = 3 | W = 5 |
|---|---|---|---|
| Tokens of one earlier tick that a token reads, mean over the 87 readers | 13.4 | 26.1 | 40.3 |
| The same, the reader that reads least | 7 | 11 | 20 |
| Readers that read all 87 (the move, the token that predicts it, the token that predicts the whole-frame summary) | 3 | 3 | 3 |

My estimate in the plan was about 22 of 87 with W = 3 and about 8 with W = 1; it is 26 and 13.

**What the mask leaves in, for the reading of the results:** with two or more layers a token can still reach every patch of an earlier tick in two steps, through that tick's move token, which has read its whole frame, and through the summaries. The tube does not cut the model off from the far past; it takes the direct, sharp reading of it away.

**The size of the things:** the disc world's food discs have radii of 8 to 11 px, so a food disc is 16 to 22 px across and lies over two to three patches each way; its poison discs have radii of 5 to 8 px (10 to 16 px across). A tube of 3 x 3 patches is 24 px wide, a tube of one patch 8 px.

### Stage 1: the mask as a mask (the dream's quality)

The masked weights are set to zero and every pair is still computed, so nothing is saved: stage 1 asks only whether the dream suffers.

**Code** (`dev/`): the field `attn_tube` (checkpoint header slot 63), the tube's table (`vm_attn_past` in `src/vm_agent.h`; `attn_past` in `reference/torch_reference.py`, a second implementation written apart from the first), and its use in the CPU model (`src/vm_agent.cpp`), in the CUDA model's batched softmax and short-block kernels and in the ring's softmax (`src/vm_cuda.cu`). A key of the reader's own tick is judged as before, a key of an earlier tick by the new table. The ring (the stored keys and values that the model acts with) runs with the tube: the move token reads everything, so its own pass is as it was.

**Lives:** vm-00144's life with the mask. The one watching transformer (2,167,202 parameters, 8 layers, width 128, 4 heads), the disc world slowed 4 times (`env.slow = 4`), a window of 16 ticks, seed 1, 240,000 ticks, `online.pred_score = 1`, a checkpoint every 5,000 ticks; one run each.

| Life | The mask | Card |
|---|---|---|
| T3 | `model.attn_tube = 3`: the 3 x 3 patches around the place predicted | the RTX 4090, alone |
| T1 | `model.attn_tube = 1`: that patch alone, and the summaries | the RTX 3090 |

**The baseline was at hand, in two runs of the same life without a mask:** vm-00144's OD4Mx and the first 240,000 ticks of vm-00145's OD4Mxx_s1 (seed 1 both).

**Scored** as those were: every checkpoint 10,000 ticks apart on the exam of the slowed world (`wm_measures.py score --decode pair --parts regular course drift --horizon 16 --chunk 16`; new discs the lives have never seen; numbers in ticks of the world not slowed).

### Stage 2: the masked pairs not computed (the saving)

Built while the lives ran, in a copy of `dev/` (the lives and every score loaded stage 1's library), and moved into `dev/` after the last score.

- For a model with a tube the CUDA update and the dream step compute and store the attention weights of the allowed pairs only: a token's own tick (at most 87 keys) and, for each earlier tick it reads, the slots of its row of the table. One softmax over both parts. Three kernels (`k_tube_fwd`, `k_tube_bwd_rows`, `k_tube_bwd_keys`: one warp a row and head, or a key and head).
- **Held to stage 1 by tests:** the forward and every gradient equal the masked dense attention's and the PyTorch reference's to rounding (`tests/test_attn_tube.py`; `CudaModel.tube_dense(True)` switches a model back to the masked dense attention).
- **`model.attn_ages` (mine, not in the plan's lives):** which earlier ticks a token reads at all. 0: every one. N > 0: only the last N. −1: only the ticks 1, 2, 4, 8, ... back. It applies to every token, also to those that read a whole tick. It needs `attn_tube`. The plan had named "a limit on how far back the tube reaches" as a table of the same kind; I built it when the first timings showed that the tube alone saves little (section 9). **No life has run with it.**
- **Timed** alone on the RTX 4090 (`bench_attn.py`, new): one update of 8 windows, the dream step, the card's memory, and a short life's ticks a second, with windows of 16, 32 and 64 ticks.

## Results

### 1. With a tube the dream is worse, in both lives

**The food held at dreamed tick 8, by stretches of six checkpoints**

| Life | 10k to 60k | 70k to 120k | 130k to 180k | 190k to 240k |
|---|---|---|---|---|
| No mask, run 1 (vm-00144) | .049 | .191 | .289 | .347 |
| No mask, run 2 (vm-00145) | .046 | .223 | .296 | .373 |
| T3: `attn_tube = 3` | .095 | .176 | .239 | .304 |
| T1: `attn_tube = 1` | .071 | .155 | .220 | .263 |
| A ruler through the last two frames | .590 | .590 | .590 | .590 |

(The share of the exam's 512 food-disc cases found within 2 px of the true place: the plan's first number.)

**The food: dreamed ticks held from the first on (the finer count), by stretches of six checkpoints**

| Life | 10k to 60k | 70k to 120k | 130k to 180k | 190k to 240k |
|---|---|---|---|---|
| No mask, run 1 (vm-00144) | 2.68 | 4.78 | 5.77 | 6.41 |
| No mask, run 2 (vm-00145) | 2.56 | 4.95 | 5.89 | 6.75 |
| T3: `attn_tube = 3` | 3.16 | 4.71 | 5.47 | 6.07 |
| T1: `attn_tube = 1` | 3.21 | 4.49 | 5.22 | 5.57 |

**The poison held at dreamed tick 8, by stretches of six checkpoints**

| Life | 10k to 60k | 70k to 120k | 130k to 180k | 190k to 240k |
|---|---|---|---|---|
| No mask, run 1 (vm-00144) | .023 | .042 | .134 | .228 |
| No mask, run 2 (vm-00145) | .024 | .051 | .137 | .222 |
| T3: `attn_tube = 3` | .024 | .067 | .126 | .192 |
| T1: `attn_tube = 1` | .020 | .038 | .084 | .103 |
| A ruler through the last two frames | .705 | .705 | .705 | .705 |

![The masked lives beside the two runs without a mask](images/lives.png)

*The two masked lives beside the two runs of the same life without a mask, on the exam's new discs. A small dot is one checkpoint, a line the mean of six. The plan reads the two right-hand stretches of the first panel.*

- **By the rule set before the lives both are "the tube costs".** In both stretches of the second half each masked life is below the lower of the two runs without a mask by more than the yardstick of .032. T3: .239 against .289 and .296, then .304 against .347 and .373. T1: .220 against .289 and .296, then .263 against .347 and .373.
- **Checkpoint by checkpoint over the second half** (the table below) T3 holds the food at dreamed tick 8 in .055 ± .011 fewer of the cases than the mean of the two runs without a mask, and T1 in .085 ± .011 fewer; the two runs differ from each other by .016 ± .014. T3 is below both runs at 9 of the 12 checkpoints and above both at one; T1 is below both at 11 and above both at none. By the finer count T3 holds the food for 5.77 dreamed ticks and T1 for 5.39, against 6.09 and 6.32.
- **How firm.** The ± above is the spread along one life, not between runs, and the yardstick is one pair of runs. By windows of six checkpoints moved through the second half (the table after the next) T1 is under the lower of the two runs by .054 to .088, over the yardstick in every window. T3 is under it by .024 to .050: over the yardstick in four of the seven windows and under it in three, where the two runs themselves are up to .034 apart. So T1's cost is firm, and T3's is about .05 in this run with an uncertainty of the yardstick's order. The independent reader drew the exam's 16 worlds again: T3 .055 lower (.035 to .074) and lower in 14 of 16 draws, T1 .085 lower (.059 to .111) and lower in all 16; the cost is not the exam's draw.
- **In ticks of life T3 is 30,000 to 50,000 ticks behind:** the six-checkpoint mean of run 1 passes T3's last one (.304) in the window 160k to 210k, and that of run 2 in the window 140k to 190k. T1's last stretch (.263) is under every such window of the second half.

**The second half (130k to 240k, 12 checkpoints): every number, and a masked life less the mean of the two runs without a mask, checkpoint by checkpoint**

|  | Run 1 | Run 2 | T3 | T1 | T3 less the two | T1 less the two | Run 2 less run 1 | T1 less T3 |
|---|---|---|---|---|---|---|---|---|
| The food held at dreamed tick 8 | .318 | .334 | .271 | .242 | -.055 ± .011 | -.085 ± .011 | +.016 ± .014 | -.030 ± .010 |
| The food: dreamed ticks held from the first on (the finer count) | 6.09 | 6.32 | 5.77 | 5.39 | -0.43 ± 0.11 | -0.81 ± 0.11 | +0.23 ± 0.12 | -0.38 ± 0.09 |
| The food: share of the true way gone | .894 | .910 | .866 | .832 | -.036 ± .005 | -.071 ± .006 | +.016 ± .005 | -.034 ± .007 |
| The food: off its heading by, px a tick (less is better) | .416 | .364 | .393 | .355 | +.003 ± .011 | -.035 ± .012 | -.052 ± .011 | -.038 ± .011 |
| The food: heading off by, degrees (less is better) | 18.8 | 16.3 | 19.5 | 20.9 | +2.0 ± 0.6 | +3.4 ± 0.7 | -2.5 ± 0.6 | +1.4 ± 0.9 |
| The poison held at dreamed tick 8 | .181 | .179 | .159 | .094 | -.021 ± .007 | -.087 ± .013 | -.002 ± .006 | -.066 ± .010 |
| The poison: dreamed ticks held from the first on (the finer count) | 4.69 | 4.85 | 4.65 | 4.13 | -0.12 ± 0.04 | -0.64 ± 0.09 | +0.16 ± 0.05 | -0.52 ± 0.06 |
| The poison: share of the true way gone | .491 | .508 | .484 | .365 | -.015 ± .008 | -.134 ± .017 | +.017 ± .011 | -.119 ± .011 |
| The poison: heading off by, degrees (less is better) | 50.1 | 49.8 | 48.2 | 50.7 | -1.7 ± 0.8 | +0.8 ± 1.1 | -0.4 ± 0.9 | +2.5 ± 0.7 |
| Next frame: skill against copy | .420 | .443 | .420 | .447 | -.011 ± .003 | +.016 ± .003 | +.022 ± .001 | +.027 ± .002 |

**The food held at dreamed tick 8 by windows of six checkpoints moved through the second half**

|  | 130k to 180k | 140k to 190k | 150k to 200k | 160k to 210k | 170k to 220k | 180k to 230k | 190k to 240k |
|---|---|---|---|---|---|---|---|
| T3 less the lower of the two runs | -.050 | -.050 | -.027 | -.024 | -.030 | -.044 | -.043 |
| T1 less the lower of the two runs | -.069 | -.068 | -.054 | -.063 | -.072 | -.088 | -.084 |
| The two runs' difference | .007 | .013 | .034 | .028 | .023 | .033 | .026 |

### 2. One patch against 3 x 3: the food a little worse, the poison far worse

- **The food, by the plan's rule: no difference read.** The rule asks for more than the yardstick in both stretches of the second half. T1 is below T3 in both, by .019 in the first (.220 against .239), which is under the yardstick, and by .041 in the second (.263 against .304), which is over it. Checkpoint by checkpoint over the second half T1 holds the food at dreamed tick 8 in .030 ± .010 fewer of the cases than T3 and for 0.38 ± 0.09 fewer dreamed ticks (the last column of the table above), below T3 at 9 of the 12 checkpoints and at 11 by the finer count.
- **The poison is where one patch costs most.** T1 holds it at dreamed tick 8 in .084 and .103 of the cases by the two stretches, against T3's .126 and .192 and the runs' .134 and .228, and .137 and .222; over the second half .087 ± .013 fewer than the runs without a mask, where T3 has .021 ± .007 fewer, and below T3 at 11 of the 12 checkpoints. A dreamed poison disc goes .365 of its true way with one patch, against .484 with 3 x 3 and .491 and .508 without a mask. (A poison disc is 10 to 16 px across and a patch is 8 px, so with one patch a token reads of the past only the part of the disc it is about to paint. Whether that is the reason was not tested.)
- **The food with one patch is slow rather than astray:** .832 of the true way gone against .866 (T3) and .894 and .910, and off its heading by .355 px a tick, no more than any other life (.393, .416, .364). By the angle, which sets those px against the shorter way gone, it is a little worse (20.9 degrees against 19.5, 18.8 and 16.3).
- **Not everything is worse with one patch.** Its next-frame skill on new discs is the highest of the four lives (.447), and it holds the exam's food discs with a radius under 9 px for longer than T3 does (5.60 dreamed ticks against 5.30; section 5).

### 3. The next frame is level overall; inside the discs a little is already lost

**The life's own next tick (skill against copy), from its log, and its speed**

| Life | 10k to 60k | 70k to 120k | 130k to 180k | 190k to 240k | Ticks a second | Hours for 240k ticks |
|---|---|---|---|---|---|---|
| No mask, run 1 (vm-00144) | -.197 | .483 | .574 | .617 | 19.0 | 3.51 |
| No mask, run 2 (vm-00145) | -.179 | .485 | .568 | .603 | 6.0 | 11.14 |
| T3: `attn_tube = 3` | .046 | .521 | .585 | .614 | 18.9 | 3.53 |
| T1: `attn_tube = 1` | .095 | .493 | .561 | .593 | 9.6 | 6.92 |

**The next frame by what a pixel shows: skill against copy, 130k to 240k**

| Life | Every pixel | The food discs' pixels | The poison discs' pixels |
|---|---|---|---|
| No mask, run 1 (vm-00144) | .420 | .820 | .433 |
| No mask, run 2 (vm-00145) | .443 | .836 | .464 |
| T3: `attn_tube = 3` | .420 | .801 | .405 |
| T1: `attn_tube = 1` | .447 | .807 | .431 |
| T3 less the two without a mask | -.011 ± .003 | -.027 ± .002 | -.044 ± .004 |
| T1 less the two without a mask | +.016 ± .003 | -.020 ± .003 | -.017 ± .003 |
| Run 2 less run 1 | +.022 ± .001 | +.016 ± .002 | +.032 ± .004 |

- **Over the whole frame next-frame skill on the exam's new discs is level:** .420 with T3 and .447 with T1 over the second half, against .420 and .443 without a mask.
- **Inside the discs' pixels it is a little lower** (found by the independent reader): the food discs .801 (T3) and .807 (T1) against .820 and .836, the poison discs .405 and .431 against .433 and .464. The background makes it up in the whole frame's number.
- **The first dreamed tick already lags a little:** a food disc on its course is .04 px (T3) and .02 px (T1) further behind after one dreamed tick (the table of section 4), where the two runs without a mask differ by .01.
- **The life's own next tick** (each patch predicted with the real patches before it in its frame) is .585 and .614 in T3's last two stretches, level with the runs without a mask (.574 and .617; .568 and .603). T1's is .561 and .593, about .01 under the lower of the two.
- So most of what a tube costs shows when the model's own frames are fed back to it for several ticks; one step shows a small part of it.
- **Stage 1 saves nothing,** as built: T3 ran at 18.9 ticks a second alone on the RTX 4090, where vm-00144's life ran at 19.0.

### 4. What is lost: the pace of a dreamed disc, and food discs outright

Counts on the scored files, made after the lives (`where146.py`); the second half's 12 checkpoints; a difference is a masked life less the mean of the two runs without a mask, checkpoint by checkpoint.

**The food held (within 2 px) by dreamed tick, 130k to 240k**

| Life | Tick 1 | Tick 2 | Tick 4 | Tick 6 | Tick 8 | Tick 12 | Tick 16 |
|---|---|---|---|---|---|---|---|
| No mask, run 1 (vm-00144) | 1.000 | .959 | .727 | .490 | .318 | .150 | .070 |
| No mask, run 2 (vm-00145) | .999 | .969 | .749 | .505 | .334 | .157 | .078 |
| T3: `attn_tube = 3` | .999 | .958 | .710 | .451 | .271 | .128 | .059 |
| T1: `attn_tube = 1` | .993 | .926 | .688 | .410 | .242 | .084 | .032 |
| T3 less the two without a mask | -.001 ± .000 | -.006 ± .002 | -.028 ± .012 | -.046 ± .015 | -.055 ± .011 | -.026 ± .009 | -.015 ± .005 |
| T1 less the two without a mask | -.007 ± .001 | -.039 ± .002 | -.050 ± .012 | -.087 ± .012 | -.085 ± .011 | -.069 ± .008 | -.042 ± .005 |
| A ruler through the last two frames | .992 | .914 | .805 | .693 | .590 | .414 | .287 |

**The poison held (within 2 px) by dreamed tick, 130k to 240k**

| Life | Tick 1 | Tick 2 | Tick 4 | Tick 6 | Tick 8 | Tick 12 | Tick 16 |
|---|---|---|---|---|---|---|---|
| No mask, run 1 (vm-00144) | 1.000 | .965 | .604 | .307 | .181 | .067 | .035 |
| No mask, run 2 (vm-00145) | 1.000 | .978 | .646 | .322 | .179 | .072 | .033 |
| T3: `attn_tube = 3` | 1.000 | .972 | .621 | .299 | .159 | .064 | .028 |
| T1: `attn_tube = 1` | .999 | .973 | .559 | .212 | .094 | .037 | .018 |
| T3 less the two without a mask | -.000 ± .000 | +.000 ± .002 | -.004 ± .006 | -.015 ± .005 | -.021 ± .007 | -.005 ± .003 | -.006 ± .002 |
| T1 less the two without a mask | -.000 ± .000 | +.002 ± .002 | -.066 ± .008 | -.102 ± .011 | -.087 ± .013 | -.032 ± .005 | -.015 ± .005 |
| A ruler through the last two frames | 1.000 | .979 | .893 | .818 | .705 | .510 | .346 |

**The food on its course: px behind and px to the side, by dreamed tick, 130k to 240k**

|  | Tick 1 | Tick 2 | Tick 4 | Tick 6 | Tick 8 |
|---|---|---|---|---|---|
| No mask, run 1 (vm-00144), px along its course (below 0: behind) | -0.09 | -0.22 | -0.51 | -0.94 | -1.52 |
| No mask, run 2 (vm-00145), px along its course (below 0: behind) | -0.08 | -0.17 | -0.44 | -0.81 | -1.26 |
| T3: `attn_tube = 3`, px along its course (below 0: behind) | -0.12 | -0.28 | -0.70 | -1.24 | -1.85 |
| T1: `attn_tube = 1`, px along its course (below 0: behind) | -0.10 | -0.27 | -0.80 | -1.58 | -2.36 |
| T3 less the two, px along its course (below 0: behind) | -0.04 ± 0.00 | -0.08 ± 0.01 | -0.22 ± 0.03 | -0.37 ± 0.05 | -0.45 ± 0.08 |
| T1 less the two, px along its course (below 0: behind) | -0.02 ± 0.00 | -0.08 ± 0.01 | -0.33 ± 0.03 | -0.70 ± 0.06 | -0.96 ± 0.08 |
| No mask, run 1 (vm-00144), px to the side | 0.25 | 0.52 | 1.19 | 1.99 | 2.88 |
| No mask, run 2 (vm-00145), px to the side | 0.21 | 0.45 | 1.07 | 1.78 | 2.59 |
| T3: `attn_tube = 3`, px to the side | 0.23 | 0.49 | 1.12 | 1.92 | 2.81 |
| T1: `attn_tube = 1`, px to the side | 0.17 | 0.38 | 0.95 | 1.70 | 2.57 |
| T3 less the two, px to the side | +0.00 ± 0.00 | +0.01 ± 0.01 | -0.01 ± 0.03 | +0.04 ± 0.06 | +0.07 ± 0.09 |
| T1 less the two, px to the side | -0.05 ± 0.00 | -0.11 ± 0.01 | -0.18 ± 0.03 | -0.18 ± 0.06 | -0.17 ± 0.09 |

**The poison on its course: px behind and px to the side, by dreamed tick, 130k to 240k**

|  | Tick 1 | Tick 2 | Tick 4 | Tick 6 | Tick 8 |
|---|---|---|---|---|---|
| No mask, run 1 (vm-00144), px along its course (below 0: behind) | -0.22 | -0.51 | -1.30 | -2.25 | -3.36 |
| No mask, run 2 (vm-00145), px along its course (below 0: behind) | -0.19 | -0.45 | -1.20 | -2.17 | -3.30 |
| T3: `attn_tube = 3`, px along its course (below 0: behind) | -0.22 | -0.51 | -1.32 | -2.31 | -3.38 |
| T1: `attn_tube = 1`, px along its course (below 0: behind) | -0.24 | -0.59 | -1.62 | -2.84 | -4.19 |
| T3 less the two, px along its course (below 0: behind) | -0.01 ± 0.00 | -0.03 ± 0.01 | -0.07 ± 0.02 | -0.10 ± 0.04 | -0.05 ± 0.05 |
| T1 less the two, px along its course (below 0: behind) | -0.03 ± 0.01 | -0.11 ± 0.02 | -0.37 ± 0.04 | -0.63 ± 0.07 | -0.86 ± 0.12 |
| No mask, run 1 (vm-00144), px to the side | 0.26 | 0.47 | 0.85 | 1.28 | 1.70 |
| No mask, run 2 (vm-00145), px to the side | 0.25 | 0.44 | 0.85 | 1.31 | 1.73 |
| T3: `attn_tube = 3`, px to the side | 0.25 | 0.42 | 0.77 | 1.18 | 1.60 |
| T1: `attn_tube = 1`, px to the side | 0.21 | 0.35 | 0.61 | 0.84 | 1.05 |
| T3 less the two, px to the side | -0.01 ± 0.00 | -0.03 ± 0.00 | -0.08 ± 0.01 | -0.12 ± 0.02 | -0.11 ± 0.04 |
| T1 less the two, px to the side | -0.05 ± 0.00 | -0.10 ± 0.00 | -0.24 ± 0.01 | -0.46 ± 0.03 | -0.66 ± 0.05 |

(The things that keep the course of the last two real frames; a food disc goes 1.5 px a dreamed tick, a poison disc .75.)

**The food not found at all, by dreamed tick, 130k to 240k**

| Life | Tick 4 | Tick 8 | Tick 12 | Tick 16 |
|---|---|---|---|---|
| No mask, run 1 (vm-00144) | .000 | .003 | .055 | .174 |
| No mask, run 2 (vm-00145) | .000 | .001 | .046 | .152 |
| T3: `attn_tube = 3` | .003 | .030 | .124 | .254 |
| T1: `attn_tube = 1` | .000 | .047 | .197 | .370 |
| T3 less the two without a mask | +.003 ± .001 | +.028 ± .004 | +.074 ± .006 | +.091 ± .009 |
| T1 less the two without a mask | +.000 ± .000 | +.044 ± .004 | +.147 ± .010 | +.207 ± .015 |

**The poison not found at all, by dreamed tick, 130k to 240k**

| Life | Tick 4 | Tick 8 | Tick 12 | Tick 16 |
|---|---|---|---|---|
| No mask, run 1 (vm-00144) | .000 | .000 | .007 | .048 |
| No mask, run 2 (vm-00145) | .000 | .002 | .007 | .047 |
| T3: `attn_tube = 3` | .000 | .000 | .010 | .051 |
| T1: `attn_tube = 1` | .000 | .002 | .008 | .031 |
| T3 less the two without a mask | +.000 ± .000 | -.001 ± .000 | +.003 ± .001 | +.003 ± .004 |
| T1 less the two without a mask | +.000 ± .000 | +.001 ± .000 | +.001 ± .002 | -.017 ± .004 |

**The bright pixels of a dreamed frame, 130k to 240k**

| Life | Dreamed tick 1 | Dreamed tick 8 | Dreamed tick 16 |
|---|---|---|---|
| No mask, run 1 (vm-00144) | 700 | 765 | 780 |
| No mask, run 2 (vm-00145) | 697 | 756 | 779 |
| T3: `attn_tube = 3` | 693 | 729 | 740 |
| T1: `attn_tube = 1` | 688 | 698 | 670 |
| The world | 695 | 695 | 695 |

- **The first dreamed ticks are held nearly alike; the gap in the share held opens by dreamed tick 4 and is largest at ticks 6 to 8.** The food with T3: .028 ± .012 fewer at tick 4 and .055 ± .011 at tick 8; with T1 .050 ± .012 and .085 ± .011, and a little at the second dreamed tick already (.926 against .959 and .969). After tick 8 the shares held come together again, because every life nears the floor of that count; the loss itself goes on (the next point).
- **The masked dreams lose food discs outright** (found by the independent reader). At dreamed tick 8 the reader of a disc's place finds no food disc at all in .030 (T3) and .047 (T1) of the cases, against .003 and .001 without a mask; at tick 16 in .254 and .370 against .174 and .152. About half of the gap in the share held at dreamed tick 8 is discs that are gone, not discs that are behind (T3: .055 fewer held, .028 more lost; T1: .085 and .044). T1's dream fades: its frames have 670 bright pixels at dreamed tick 16 where the world has 695, and the dreams without a mask grow to 780.
- **The poison is not lost more often** (at dreamed tick 16 in .051 and .031 of the cases against .048 and .047).
- **A dreamed food disc that is still there falls further behind.** By dreamed tick 8 a food disc on its course is 1.85 px behind with T3 and 2.36 px with T1, against 1.52 and 1.26 without a mask (.45 ± .08 and .96 ± .08 px more than their mean), where a food disc goes 12 px in 8 ticks. These px are counted over the discs that are found. T3's is no further to the side (+.07 ± .09 px); T1's is a little nearer its course (−.17 ± .09).
- **The poison on its course.** With T3 it is no further behind (−.05 ± .05 px at tick 8) and a little nearer its course (−.11 ± .04 px). With T1 it is .86 ± .12 px further behind (4.19 px behind, where the disc goes 6 px) and .66 ± .05 px nearer its course: a disc that hardly moves stays near its line.
- **So the food loses two things, its pace and whole discs; the poison its pace; neither its heading.** The plan's numbers say the same of the pace (the second half's table in section 1): the share of the true way gone is .866 (T3) and .832 (T1) against .894 and .910 for the food, .484 and .365 against .491 and .508 for the poison. The heading in px a tick is no worse; by the angle it is 2.0 ± 0.6 and 3.4 ± 0.7 degrees worse, about what the two runs without a mask differ by (2.5 ± 0.6).
- **Why is not known.** The pace is what every life in this slowed world is still learning: without a mask the food goes .433, .791, .884 and .905 of its way by the four stretches (run 1). T3's last stretch (.881 of the way, .304 held) is where the runs without a mask stood a stretch earlier (.884 and .897 of the way, .289 and .296 held). So the files cannot tell "the far tokens of earlier ticks carry the pace" from "the mask slows the life, and the pace is what is being learnt at this age".

### 5. The frame's edge, and other groups of the exam's cases

The world is a torus and the tube does not wrap. A disc whose paint crosses the frame's edge is drawn on both sides of the frame, and a token that predicts a patch at one side cannot read the patches of earlier ticks at the other. The plan's count, which named the food: the exam's cases whose disc's paint crosses the frame's edge in the last 8 real ticks of the exam or the first 8 dreamed ones (377 of the 512 food cases; 16 ticks of the exam are 64 of the slowed world, four of the model's windows), against the others. The same count for the poison (280 of 512 cases) and the other groups were added after the lives. A case is one of the exam's 32 discs of a kind at one of 16 starts.

**The exam's discs in groups, 130k to 240k: dreamed ticks held from the first on (the finer count), and the share held at dreamed tick 8**

| Group (discs of 512), number | Run 1 | Run 2 | T3 | T1 | T3 less the two | T1 less the two |
|---|---|---|---|---|---|---|
| The food: radius under 9 px (224), ticks | 5.69 | 5.96 | 5.30 | 5.60 | -0.53 ± 0.15 | -0.23 ± 0.14 |
| The food: radius under 9 px (224), at tick 8 | .304 | .308 | .239 | .263 | -.067 ± .014 | -.043 ± .018 |
| The food: radius of 9 px or more (288), ticks | 6.40 | 6.60 | 6.14 | 5.23 | -0.36 ± 0.11 | -1.27 ± 0.12 |
| The food: radius of 9 px or more (288), at tick 8 | .329 | .355 | .297 | .225 | -.046 ± .012 | -.117 ± .014 |
| The food: its paint crosses the frame's edge (377), ticks | 6.20 | 6.36 | 5.77 | 5.35 | -0.52 ± 0.12 | -0.93 ± 0.12 |
| The food: its paint crosses the frame's edge (377), at tick 8 | .323 | .332 | .271 | .233 | -.056 ± .012 | -.094 ± .013 |
| The food: it does not (135), ticks | 5.79 | 6.20 | 5.79 | 5.51 | -0.20 ± 0.13 | -0.48 ± 0.11 |
| The food: it does not (135), at tick 8 | .306 | .343 | .273 | .265 | -.051 ± .012 | -.059 ± .013 |
| The food: another disc's rim within 8 px at the last real tick (389), ticks | 5.86 | 6.02 | 5.56 | 5.09 | -0.38 ± 0.11 | -0.85 ± 0.11 |
| The food: another disc's rim within 8 px at the last real tick (389), at tick 8 | .292 | .305 | .252 | .221 | -.046 ± .010 | -.077 ± .011 |
| The food: none (123), ticks | 6.84 | 7.25 | 6.44 | 6.35 | -0.61 ± 0.14 | -0.70 ± 0.17 |
| The food: none (123), at tick 8 | .402 | .428 | .333 | .308 | -.082 ± .016 | -.107 ± .018 |
| The food: keeps its course through dreamed tick 8 (270), ticks | 6.89 | 7.33 | 6.65 | 6.51 | -0.45 ± 0.16 | -0.60 ± 0.18 |
| The food: keeps its course through dreamed tick 8 (270), at tick 8 | .397 | .427 | .353 | .342 | -.059 ± .018 | -.070 ± .020 |
| The food: turns or is pushed before it (242), ticks | 5.21 | 5.20 | 4.79 | 4.15 | -0.41 ± 0.07 | -1.05 ± 0.05 |
| The food: turns or is pushed before it (242), at tick 8 | .230 | .231 | .180 | .129 | -.050 ± .008 | -.101 ± .008 |
| The poison: its paint crosses the frame's edge (280), ticks | 4.64 | 4.89 | 4.37 | 3.99 | -0.40 ± 0.07 | -0.77 ± 0.11 |
| The poison: its paint crosses the frame's edge (280), at tick 8 | .170 | .184 | .133 | .080 | -.043 ± .008 | -.096 ± .016 |
| The poison: it does not (232), ticks | 4.76 | 4.81 | 4.99 | 4.30 | +0.20 ± 0.06 | -0.49 ± 0.09 |
| The poison: it does not (232), at tick 8 | .194 | .174 | .191 | .110 | +.006 ± .009 | -.075 ± .011 |
| The poison: another disc's rim within 8 px at the last real tick (361), ticks | 4.45 | 4.57 | 4.36 | 4.04 | -0.15 ± 0.04 | -0.47 ± 0.09 |
| The poison: another disc's rim within 8 px at the last real tick (361), at tick 8 | .164 | .163 | .138 | .093 | -.025 ± .005 | -.070 ± .013 |
| The poison: none (151), ticks | 5.28 | 5.53 | 5.33 | 4.35 | -0.07 ± 0.10 | -1.05 ± 0.12 |
| The poison: none (151), at tick 8 | .222 | .219 | .210 | .094 | -.011 ± .017 | -.127 ± .016 |
| The poison: keeps its course through dreamed tick 8 (310), ticks | 4.87 | 5.03 | 4.93 | 4.25 | -0.02 ± 0.06 | -0.70 ± 0.11 |
| The poison: keeps its course through dreamed tick 8 (310), at tick 8 | .181 | .174 | .173 | .082 | -.005 ± .010 | -.095 ± .015 |
| The poison: turns or is pushed before it (202), ticks | 4.42 | 4.59 | 4.22 | 3.96 | -0.28 ± 0.05 | -0.55 ± 0.08 |
| The poison: turns or is pushed before it (202), at tick 8 | .181 | .188 | .139 | .111 | -.046 ± .006 | -.073 ± .012 |

**The splits, 130k to 240k: one group's dreamed ticks held less its complement's**

| Split | Run 1 | Run 2 | T3 | T1 | T3 less the two | T1 less the two | Run 2 less run 1 |
|---|---|---|---|---|---|---|---|
| The food: radius under 9 px less 9 px or more | -0.71 | -0.65 | -0.85 | +0.37 | -0.17 ± 0.10 | +1.05 ± 0.12 | +0.06 ± 0.16 |
| The food: its paint crosses the frame's edge less it does not | +0.41 | +0.17 | -0.02 | -0.16 | -0.31 ± 0.10 | -0.45 ± 0.08 | -0.24 ± 0.09 |
| The food: another disc's rim within 8 px less none | -0.98 | -1.23 | -0.88 | -1.26 | +0.23 ± 0.09 | -0.15 ± 0.13 | -0.25 ± 0.09 |
| The food: keeps its course through dreamed tick 8 less turns or is pushed | +1.68 | +2.13 | +1.86 | +2.36 | -0.05 ± 0.11 | +0.46 ± 0.15 | +0.45 ± 0.13 |
| The poison: its paint crosses the frame's edge less it does not | -0.13 | +0.08 | -0.62 | -0.31 | -0.60 ± 0.09 | -0.29 ± 0.06 | +0.21 ± 0.09 |
| The poison: another disc's rim within 8 px less none | -0.83 | -0.96 | -0.97 | -0.31 | -0.08 ± 0.10 | +0.58 ± 0.06 | -0.13 ± 0.10 |
| The poison: keeps its course through dreamed tick 8 less turns or is pushed | +0.45 | +0.44 | +0.70 | +0.29 | +0.26 ± 0.08 | -0.15 ± 0.06 | -0.01 ± 0.08 |

A split is read here against what the two runs without a mask differ by in the same split (the last column). The independent reader also made a split with no meaning (the paint crossing the frame's centre lines): it gives +0.33 ± 0.11 ticks for T3's food, so a split of about 0.3 ticks between complements of some 130 cases says nothing.

- **The frame's edge, the poison with T3: the loss lies at the edge.** The poison whose paint crosses the edge is held for 0.40 ± 0.07 fewer dreamed ticks than without a mask (4.37 against 4.64 and 4.89), the other for 0.20 ± 0.06 more (4.99 against 4.76 and 4.81): a split of −0.60 ± 0.09 ticks, where the two runs differ by +0.21 ± 0.09 in it. The reader found it against each run alone and in each of three stretches, and nothing in the split by the centre lines (+0.08). One run stands behind it.
- **The frame's edge, the food: no edge effect is read.** T3's split is −0.31 ± 0.10 ticks and T1's −0.45 ± 0.08, where the two runs differ by −0.24 ± 0.09 in the same split; at dreamed tick 8 T3 has none (.056 ± .012 fewer at the edge, .051 ± .012 away from it). T1's poison: −0.29 ± 0.06, weak.
- **The size of the disc, T1: the loss is on the larger food discs.** With one patch a radius of 9 px or more loses 1.27 ± 0.12 dreamed ticks (5.23 against 6.40 and 6.60) and a radius under 9 px 0.23 ± 0.14: a split of +1.05 ± 0.12, where the two runs differ by +0.06 ± 0.16. T3 has no such split (−0.17 ± 0.10). Two readings are open on this seed: a large disc does not fit a tube of one patch, or T1 does not learn the sizes of its own two discs (9.5 and 10.9 px), which are the large ones; on its own world T1 stops gaining after 120,000 ticks (section 13).
- **A neighbour, T1's poison:** it loses 1.05 ± 0.12 ticks with no other disc's rim within 8 px and 0.47 ± 0.09 with one (a split of +0.58 ± 0.06; the two runs −0.13 ± 0.10). Not explained.
- **A turn or a push, T3's poison:** it loses 0.28 ± 0.05 ticks when it turns or is pushed in the dream's first 8 ticks and nothing when it keeps its course (a split of +0.26 ± 0.08; the two runs −0.01 ± 0.08).
- **Not read:** the food by a turn or a push with T1 (+0.46 ± 0.15, and the two runs differ by +0.45 ± 0.13), the food by a neighbour (T3 +0.23 ± 0.09, the two runs −0.25 ± 0.09).
- **The plan's narrower group** (the cases that stay a patch clear of every edge all that time: 37 food cases, 102 poison cases; `edge146.py`) says the same of the poison with T3 (held at dreamed tick 8 in .190 of the cases against .199 and .156) and has too few food cases to add to the above.
- The groups overlap and one run a life stands behind each number: they say where to look, not why.

### 6. In the first 60,000 ticks the masked lives are ahead

Outside the plan's reading, which is of the second half. The numbers are in the tables of sections 1 and 3. On the lives' own world the reader's scores show the same lead at 60,000 ticks (section 13).

- **The life's own picture of its next tick beats copying the last frame sooner:** from tick 8,000 with W = 1 and from tick 10,000 with W = 3, against 14,000 in both runs without a mask (the first log row, of a thousand ticks, whose error is under copy's). Over the first stretch its skill is .095 and .046 against −.197 and −.179.
- **On the exam's new discs the first stretch is ahead too.** The next frame: skill .337 (T1) and .310 (T3) against .239 and .241, above both runs at all six checkpoints. The food held at dreamed tick 8: .071 and .095 against .049 and .046; T3 is above both runs at all six checkpoints and by more than the yardstick, T1 at five of six and by less than the yardstick (.023 ± .003 above their mean). By the finer count 3.21 and 3.16 dreamed ticks against 2.68 and 2.56.
- **The lead in the dream is gone by the second stretch** (70k to 120k: .155 and .176 against .191 and .223).
- My reading, not tested: with fewer keys to choose among, a token finds the ones that matter sooner; what the mask keeps from it costs later, when a life without a mask has learnt where to look.

### 7. The mask at the exam only, and the mask taken off (mine; added after the lives; no new life)

The owner asked (2026-12-07, on the interim numbers) how much worse a masked model learns and infers. To set the two apart, checkpoints at hand were scored with the mask switched at the exam only: the header's `attn_tube` changed in a copy, the weights untouched (`infer146.py`; the six checkpoints 190k to 240k; my expectations written before the first score, `exp_00146/infer_prediction.md`).

**The mask switched at the exam: the mean of six checkpoints (190k to 240k) and its standard error**

| Weights, and the attention at the exam | The food held at dreamed tick 8 | The food: dreamed ticks held | The poison held at dreamed tick 8 | The poison: dreamed ticks held | Next frame: skill against copy | The food held at dreamed tick 1 | The food: share of the true way gone | Checkpoints |
|---|---|---|---|---|---|---|---|---|
| The run without a mask (vm-00144), as it lived | .347 ± .017 | 6.41 ± 0.16 | .228 ± .014 | 5.08 ± 0.12 | .421 ± .003 | 1.000 ± .000 | .905 ± .006 | 6 |
| The same weights dreamed through a tube of 3 x 3 patches | .119 ± .007 | 3.67 ± 0.07 | .187 ± .011 | 4.57 ± 0.09 | .318 ± .003 | .984 ± .001 | .808 ± .007 | 6 |
| T3 (lived with the tube of 3 x 3), as it lived | .304 ± .009 | 6.07 ± 0.08 | .192 ± .013 | 4.94 ± 0.11 | .417 ± .003 | .999 ± .000 | .881 ± .004 | 6 |
| The same weights dreamed with the mask off | .036 ± .005 | 1.46 ± 0.01 | .052 ± .007 | 1.98 ± 0.03 | -1.208 ± .005 | .630 ± .001 | .529 ± .008 | 6 |

- **A life without a mask cannot dream through the tube.** Its weights, dreamed through the tube of 3 x 3 patches, hold the food at dreamed tick 8 in .119 ± .007 of the cases, against .347 as they lived and .304 for the life that lived with that tube; by the ticks held 3.67 against 6.41 and 6.07; next-frame skill falls from .421 to .318. So what the tube costs T3 is not what a mask costs at the exam: a life with the mask learns to do with what it shows, and makes up most of what a mask put on afterwards takes away. The poison is the exception: through the tube these weights hold it in .187 of the cases, as T3 does (.192).
- **A life with the tube cannot dream without it.** T3's weights with the mask off hold the food at dreamed tick 8 in .036 ± .005 of the cases and at the first dreamed tick in .630, and their next frame is far worse than copying the last (skill −1.208). The keys they never read enter their sums and break the picture.
- **So the mask belongs to the weights that lived with it.** A cheaper dream for a life that learns with full attention is not to be had by masking at the exam. This is shown for one mask (W = 3), one life each way, six checkpoints.
- My expectations: for the first "under .15", which came; for the second "about .25", wrong by far.
- Not scored: the run without a mask through a tube of one patch (named "if time allows").

### 8. Stage 2 computes the same model

**By the tests** (`tests/test_attn_tube.py`, 77 tests): with only the tube's pairs computed, the loss and every gradient equal those of the masked dense attention to rounding (`test_only_the_tubes_pairs_gives_the_dense_gradients`, `..._gives_the_dense_forward`), and both equal the PyTorch reference's (`test_gpu_loss_and_grads_match_reference`), on eight small models: W = 1 and 3, with and without the pyramid of summaries and the age key, the watching transformer's own layout of 87 tokens, a model with short windows (another kernel), and three settings of `attn_ages`. A step mask with a tube matches the reference. The table itself is tested apart from any model: the C++ table against the reference's for W = 1, 3 and 5, cells checked by hand, and, in a model of one layer, that flipping a patch outside the tube at an earlier tick leaves a prediction unchanged while flipping one inside it, or the same patch with the tube off, changes it.

**On the T3 life itself** (`stage2_146.py`; alone on the RTX 4090):

- **Its last checkpoint scored again with stage 2's library gives the same exam:** of the summary's 3,355 numbers 6 differ, the most in the fifth digit (the bright pixels of a frame at dreamed tick 7: 719.391 against 719.387); a thing is held or not in the same 16,384 of 16,384 cases, and the error of 4,095 of the 4,096 dreamed frames is the same to a part in a million. The dreams took 169 s against 179.
- **Its first 2,000 ticks run again with stage 2's library** are the same life as far as two runs of one life are: the error of the life's own picture over the first and the second thousand ticks is 3.256 and 1.078 million against the life's own 3.252 and 1.105 (the two runs without a mask, the same code on two cards: 3.703 and 1.767 against 3.698 and 1.732). A life on a card does not repeat bit for bit, so no closer check of a whole life is to be had.

**A model without a mask is as it was** (`nomask146.py`; the code of this commit, alone on the RTX 4090):

- **vm-00144's last checkpoint scored again gives the same summary in every one of its 3,355 numbers.**
- **The first 2,000 ticks of the life without a mask, run again,** are that life as far as two runs of it are: the error of the life's own picture over the first and the second thousand ticks is 3.710 and 1.786 million, against 3.703 and 1.767 in vm-00144's run and 3.698 and 1.732 in vm-00145's.

### 9. What stage 2 saves: little with the tube alone

**Alone on the RTX 4090** (`bench_attn.py`: random frames, 3 warm-up rounds, the mean of 20; `timing/alone_4090_v3.jsonl`). An update is the life's: the newest window and 7 replayed ones. In brackets: times faster than full attention at the same window.

**One update of 8 windows, ms**

| Attention | Window 16 | Window 32 | Window 64 |
|---|---|---|---|
| Full attention | 39.1 | 153.3 | out of memory |
| Tube 3 | 38.4 (1.02) | 114.8 (1.34) | out of memory |
| Tube 1 | 30.2 (1.29) | 80.3 (1.91) | 250.1 |
| Tube 5 (no life has run with it) | 47.3 (0.83) | 152.8 (1.00) | out of memory |
| Tube 3, every pair computed and masked (stage 1) | 38.7 (1.01) | 151.3 (1.01) | out of memory |
| Tube 1, every pair computed and masked (stage 1) | 38.5 (1.01) | 150.2 (1.02) | out of memory |
| Tube 5, every pair computed and masked | 38.9 (1.00) | 152.2 (1.01) | out of memory |

**The card's memory for the update, GB**

| Attention | Window 16 | Window 32 | Window 64 |
|---|---|---|---|
| Full attention | 3.15 | 10.45 | out of memory |
| Tube 3 | 1.78 | 4.81 | out of memory |
| Tube 1 | 1.50 | 3.63 | 9.81 |
| Tube 5 (no life has run with it) | 2.10 | 6.12 | out of memory |

**One dream step of 16 windows (the exam's), ms**

| Attention | Window 16 | Window 32 | Window 64 |
|---|---|---|---|
| Full attention | 30.9 | 106.8 | out of memory |
| Tube 3 | 28.8 (1.07) | 83.7 (1.28) | out of memory |
| Tube 1 | 23.3 (1.32) | 60.5 (1.77) | 180.0 |
| Tube 5 (no life has run with it) | 34.9 (0.88) | 109.4 (0.98) | out of memory |

**A short life's ticks a second** (the experiment's life for 300 or 600 ticks, a log row every 100 ticks, the mean of the rows after the first third; `timing/life_tps_v3.txt`)

| Attention | Window 16 | Window 32 | Window 64 |
|---|---|---|---|
| Full attention | 20.6 | 5.8 | not run (the update does not fit) |
| Tube 3 | 20.3 | 7.3 | not run (the update does not fit) |
| Tube 1 | 24.5 | 9.8 | 3.4 |

- **With W = 3 nothing is saved at the window of 16 ticks** (38.4 ms an update against 39.1; a life at 20.3 ticks a second against 20.6) and a quarter of the update's time at 32 ticks (114.8 ms against 153.3). With W = 1 an update is 1.29 times faster at 16 ticks and 1.91 times at 32.
- **A tube of 5 x 5 patches is slower than full attention at 16 ticks** (47.3 ms against 39.1) and level with it at 32 (152.8 against 153.3): for a tube that wide the masked dense attention (38.9 ms) is the cheaper path.
- **The memory falls by more than the time:** 1.78 and 1.50 GB against 3.15 at 16 ticks, 4.81 and 3.63 against 10.45 at 32. A window of 64 ticks does not fit the card with full attention (one buffer of 7.9 billion numbers) nor with W = 3 (4.9 billion); it fits with W = 1 (9.81 GB, 250 ms an update).
- **My expectation in the plan was wrong:** "about 2 times at a window of 16 and 2 to 3 times at 32; a window of 64 does not fit a card today and should with the tube". It is 1.0 to 1.3 times and 1.3 to 1.9 times, and the window of 64 fits with W = 1 only.
- **Timed twice.** The tables are of 23:39, with the kernels as they are in `dev/` (after the code reading they got explicit barriers, section 12). The first timing, of 22:14 (`timing/alone_4090_v2.jsonl`, without the tube of 5), differs from it by at most 0.6% in an update and 0.8% in a dream step.

### 10. Why: the tube still reads every earlier tick, and a gathered pair is dear

**The pairs, counted** (`pairs146.py`; the mean number of keys a token of a window reads: its own tick's tokens up to itself, and at each earlier tick what the table leaves it; in brackets: times fewer than full attention):

| Attention | Window 16 | Window 32 | Window 64 |
|---|---|---|---|
| Full attention | 696 | 1,392 | 2,784 |
| Tube 5 | 346 (2.0) | 669 (2.1) | 1,314 (2.1) |
| Tube 3 | 240 (2.9) | 449 (3.1) | 867 (3.2) |
| Tube 1 | 144 (4.8) | 252 (5.5) | 466 (6.0) |
| Tube 3, the last 4 ticks | 132 (5.3) | 140 (9.9) | 144 (19.3) |
| Tube 1, the last 4 ticks | 89 (7.8) | 93 (14.9) | 95 (29.2) |
| Tube 3, the ticks 1, 2, 4, 8, ... back | 124 (5.6) | 149 (9.3) | 175 (15.9) |
| Tube 1, the ticks 1, 2, 4, 8, ... back | 85 (8.2) | 98 (14.2) | 111 (25.0) |

**Where an update's time goes** (the library built with its timers, `-DVM_PROF`; `timing/profile_4090_v3.txt`; ms; a pair is one key read by one token in one head of one layer of one window, forward and backward):

| Window | Attention | The update | Attention, forward | Attention, backward | Everything else | Keys a token reads (mean) | Attention's time a pair, ns | Times a dense pair |
|---|---|---|---|---|---|---|---|---|
| 16 | Full attention | 40.0 | 10.2 | 19.8 | 10.0 | 696 | 0.12 |  |
| 16 | Tube 3 | 39.2 | 9.8 | 19.3 | 10.2 | 240 | 0.34 | 2.8 |
| 16 | Tube 1 | 31.0 | 7.1 | 13.7 | 10.2 | 144 | 0.40 | 3.3 |
| 16 | Tube 3, the ticks 1, 2, 4, 8, ... back | 23.6 | 4.6 | 8.8 | 10.2 | 124 | 0.30 | 2.5 |
| 16 | Tube 1, the ticks 1, 2, 4, 8, ... back | 20.1 | 3.5 | 6.4 | 10.2 | 85 | 0.33 | 2.7 |
| 32 | Full attention | 155.1 | 43.3 | 93.7 | 18.1 | 1,392 | 0.14 |  |
| 32 | Tube 3 | 115.5 | 32.8 | 64.4 | 18.3 | 449 | 0.30 | 2.2 |
| 32 | Tube 1 | 80.9 | 21.4 | 41.3 | 18.3 | 252 | 0.35 | 2.5 |
| 32 | Tube 3, the ticks 1, 2, 4, 8, ... back | 48.3 | 10.2 | 19.9 | 18.1 | 149 | 0.28 | 2.1 |
| 32 | Tube 1, the ticks 1, 2, 4, 8, ... back | 39.0 | 7.3 | 13.6 | 18.1 | 98 | 0.30 | 2.2 |

Three things hold the saving down:

1. **The tube reads every earlier tick,** so the pairs still grow with the square of the window. It takes a constant share away: 2.9 to 3.2 times fewer pairs with W = 3, 4.8 to 6.0 with W = 1.
2. **A pair that is gathered costs 2 to 3.3 dense pairs.** Full attention is matrix products, which the card does at 0.12 to 0.14 ns a pair; the tube's kernels fetch each key by its slot and take 0.28 to 0.40 ns. With W = 3 at 16 ticks the two cancel: 2.9 times fewer pairs at 2.8 times the price.
3. **A part of the update is not attention** (10 ms of 40 at 16 ticks, 18 of 155 at 32: the layers' other parts, the heads, the embedding), and a life's tick has 8 to 11 ms more outside the update at 16 ticks and 13 to 23 at 32 (its own picture of the tick, the move, the world).

**Found by the profile, and a gain for every model with an age key:** the gradient of the age key, a batched matrix product of four small problems a layer, took 6.5 ms of every update at 16 ticks (13.0 at 32), whatever the attention. It is now one matrix product for all heads and a fold (0.2 and 0.4 ms). Every timing above is taken with it; full attention at 16 ticks went from 45.3 ms an update to 39.1, and a short life without a mask runs at 20.6 ticks a second (vm-00144's whole life: 19.0).

### 11. Thinned ticks (`model.attn_ages`; mine; timed, not lived)

What would break the square is a table that reads only some of the earlier ticks. Two were built and timed: the last 4 ticks, and the ticks 1, 2, 4, 8, ... back (at a window of 16 ticks 4 earlier ticks of 15, at 32 ticks 5 of 31, at 64 ticks 6 of 63). **No life has run with either; what they do to the dream is not known.**

| Attention | Update ms, window 16 | Window 32 | Window 64 | Memory GB, window 16 | Window 32 | Window 64 | A short life's ticks a second, window 16 | Window 32 | Window 64 |
|---|---|---|---|---|---|---|---|---|---|
| Full attention | 39.1 | 153.3 | out of memory | 3.15 | 10.45 |  | 20.6 | 5.8 |  |
| Tube 3, the ticks 1, 2, 4, 8, ... back | 22.9 (1.71) | 47.6 (3.22) | 102.8 | 1.36 | 2.78 | 5.71 | 32.7 | 16.4 | 7.8 |
| Tube 1, the ticks 1, 2, 4, 8, ... back | 19.5 (2.01) | 38.4 (3.99) | 79.3 | 1.28 | 2.59 | 5.25 | 36.9 | 19.6 | 9.8 |
| Tube 3, the last 4 ticks | 23.6 (1.66) | 45.2 (3.39) | 89.6 | 1.36 | 2.71 | 5.40 |  |  |  |
| Tube 1, the last 4 ticks | 19.8 (1.97) | 36.8 (4.16) | 71.8 | 1.28 | 2.55 | 5.09 |  |  |  |

![The update's time and memory by the window](images/cost.png)

*One update of 8 windows alone on the RTX 4090, and the card's memory for it, by the window (both axes logarithmic). Full attention and the tube of 3 x 3 patches end at 32 ticks: at 64 they do not fit the card.*

- With the ticks thinned an update grows about as the window does (22.9, 47.6 and 102.8 ms with W = 3), not as its square.
- **A window of 32 ticks with W = 3 and the ticks 1, 2, 4, 8, 16 back costs a fifth more than the window of 16 costs today** (47.6 ms an update against 39.1; a short life at 16.4 ticks a second against 20.6), and a window of 64 ticks with it (7.8 ticks a second) is faster than the window of 32 with full attention (5.8).
- **The timed gain is of the tube and the thinning together.** Thinning alone, with every token of the ticks that are read (a tube as wide as the frame, `attn_tube = 15`; `timing/wide_tube_thinned.jsonl`), takes 42.5 ms an update at 16 ticks by these kernels, which is slower than full attention (39.1), 99.0 at 32 ticks (1.55 times faster) and 230.4 at 64. It grows with the window too; its price a pair is the gathered one.
- The floor is the part that is not attention: at 16 ticks it is half of the fastest variant's update (10.2 ms of 20.1).

### 12. The code, read independently

An independent reader (a fresh agent given the specification and the code, not my conclusions) reviewed stage 1 and stage 2 while the second life ran. Its report, its scripts and what was done about each point: `exp_00146/review_code/`.

- **No wrong behaviour was found.** Its own implementation of the table, from the plan's words, agrees with the C++ table and with the reference's in every cell of 49 combinations of layout and W (W = 1 to 17). In one-layer models it changed one token at a time and listed which outputs change: in the CPU model, the CUDA update of both stages, the dream's step and the short-block kernel every allowed pair was read and no forbidden one (with W = 3 on the CUDA update: 57,063 allowed pairs, 215,421 forbidden). The ring, up to 100 ticks past its wrap, agrees with a streaming reference of its own to 3.4e-8. The age key's new gradient is the old sum (a relative difference of 2.0e-7 to 4.5e-7 on models without a tube).
- **Three of my tests could not see what they were named for,** shown by running them against libraries with one fault each. The ring's tests with a tube passed with the tube left out of the ring (an untrained model barely attends, and what the ring gives out comes from tokens that read everything). Nothing tested the sparse weights against what an earlier pass had left in the shared buffers. The test of sparse against dense gradients compared flat vectors with a tolerance set by the largest tensor, under which the age keys' whole gradient lay. Four tests were added or sharpened (`test_the_ring_reads_through_the_tube`, `test_the_tubes_pairs_after_a_dense_pass_in_the_same_buffers`, a tensor-by-tensor comparison, `test_what_the_dreams_step_cannot_see`); the faulty libraries now fail them.
- **The new kernels relied on a warp's lanes running in step:** one lane wrote what the others read, with no barrier between. Nothing went wrong in its runs or mine on the RTX 4090; explicit barriers (`__syncwarp`) were added and the timing taken again (section 9).
- **`letter_ce.py` would have scored a tube model with full attention.** It now refuses one, as `reference/text_dream.py` does.
- **Not checked by it, checked by me:** header slot 63 of the lives' checkpoints holds 3 (T3) and 1 (T1), and 0 in both runs without a mask.

### 13. The report, read independently

An independent reader (a fresh agent given the report, the plan, the files and the brief to find what is wrong or overstated; its scripts and scores: `exp_00146/review/`) read the report before any of it went to the owner as a result, except the interim numbers of the first life, which the owner had asked for and got labelled as not yet read.

- **What it found right:** the plan's rule applied as written (the plan's dated copy is older than the lives); the four lives' configs differing in the mask only; the mask's table equal to one it built from this report's words; every cell of the tables it recounted; the timing, of which it ran nine rows again within 0.3%; the copies of section 7 differing from their checkpoints in the header's one number; and two of the lives' checkpoints scored again on both cards with stage 2 holding the same cases.
- **What it found missing, now in the report:** the food discs the masked dreams lose outright (section 4); the next frame inside the discs' pixels (section 3); the verdict by moving windows, which shows T3's margin thinner than my summary read (section 1); and the lives' own world (below).
- **What it found too strong, now rewritten:** "what is lost is the pace" and "what the far tokens give is the pace of a thing", a cause the counts do not carry (section 4); the frame's edge for the food, and two other splits no larger than what the two runs without a mask differ by (section 5); "T1 costs more by every number"; "about 60,000 ticks behind", the upper end; the pair counts of the first proposal, which were too cautious; and "the square is broken by reading fewer earlier ticks", which hid that the timed gain is of the tube and the thinning together (section 11).
- **The rewritten parts were not read again.**

**The lives' own world** (the reader's scores: the home set of 64 starts, one checkpoint an age; the same stretch of the world for all three lives, which share their seed; a lead, not a reading):

| Ticks | The food: dreamed ticks held, run 1, T3, T1 | The food held at dreamed tick 8 | The poison: dreamed ticks held | Next frame: skill against copy |
|---|---|---|---|---|
| 60k | 3.22, 4.08, 4.12 | .062, .094, .164 | 2.81, 3.09, 3.06 | .544, .570, .591 |
| 120k | 5.28, 4.77, 4.85 | .195, .172, .148 | 4.14, 3.99, 3.51 | .673, .646, .658 |
| 180k | 6.19, 6.07, 4.91 | .273, .305, .188 | 5.09, 4.63, 4.10 | .713, .698, .664 |
| 240k | 7.31, 5.95, 4.95 | .398, .297, .188 | 5.84, 5.57, 4.74 | .738, .726, .699 |

- On its own two food discs T1 stops gaining after 120,000 ticks (4.85, 4.91 and 4.95 dreamed ticks) where the life without a mask goes on (5.28, 6.19, 7.31). T3 is level with it at 180,000 ticks and behind at 240,000.
- The early lead shows at home too (60,000 ticks).
- T1's next frame of its own discs is lower from 180,000 ticks on (.664 and .699 against .713 and .738).

## Against the readings set before any life

| The plan's reading | What came |
|---|---|
| A masked life against the two runs without a mask: the food held at dreamed tick 8, both stretches of the second half, by more than .032 | T3: "the tube costs" (.239 against .289 and .296; .304 against .347 and .373). T1: "the tube costs" (.220; .263) |
| T1 against T3, the same rule | No difference read: under the yardstick in the first stretch (.019), over it in the second (.041); T1 is the lower in both |
| The frame's edge (the food) | No edge effect read for the food: T3's split of −0.31 ± 0.10 dreamed ticks is what the two runs without a mask differ by in the same split (−0.24 ± 0.09), and at dreamed tick 8 there is none. Added: with T3 the poison's loss lies at the edge (−0.60 ± 0.09) |
| Stage 2 held to stage 1 | By the tests, and the T3 life's last checkpoint scored with it gives the same exam |
| Stage 2 timed with windows of 16, 32 and 64 ticks | W = 3 and W = 1: 1.02 and 1.29 times faster at 16 ticks, 1.34 and 1.91 at 32; 64 ticks fit with W = 1 only |

**What it decides, by the plan.** The plan named three cases. "T3 costs nothing that is read": no. Of the other two, "T3 costs and T1 costs more: the reach matters; the next arm is W = 5" and "both cost alike: something other than the tube's width is lost, and stage 2 waits", the result lies between. Both lives cost by the rule. In the dream T1 costs more (the food .085 against .055 under the runs without a mask, the poison .087 against .021), but by the plan's own rule for the food the two tubes are not told apart. So a part of the cost is there with a tube 3 patches wide, which is wider than a disc, and a part grows as the tube narrows. Stage 2 was built while the lives ran, as the plan had it. Its timing says of the arm W = 5 that it cannot save time at the window of 16 ticks (47.3 ms an update against 39.1 with full attention).

## My expectations (written in the task plan before any life)

- "T3 level with the baseline (no difference read), about one chance in two; ahead, one in four; behind, one in four": behind, the case I gave one chance in four. It is ahead only in the first 60,000 ticks.
- "T1 behind T3: three chances in five": behind in the dream; by the plan's rule for the food, not read.
- "The frame's edge is held worse with the tube than without": not borne out for the food, which is what the plan's count named. The poison with W = 3 shows it.
- The table: "about 22 of 87 with W = 3, about 8 with W = 1": 26 and 13.
- Stage 2: "about 2 times at a window of 16 and 2 to 3 times at 32; a window of 64 does not fit a card today and should with the tube": wrong. It is 1.0 to 1.3 times and 1.3 to 1.9 times, and 64 ticks fit with W = 1 only.
- The mask switched at the exam (written before its scores, `exp_00146/infer_prediction.md`): the run without a mask through the tube, "under .15": .119. The tube-trained life without its mask, "about .25": .036, wrong by far.

## What it says

1. **A tube through the past is not free for the dream.** With one patch the share of new food discs held at dreamed tick 8 is lower by about a quarter (.242 against .318 and .334 over the second half), firmly, and the poison is held half as often. With the place and a patch around it the share is lower by about a sixth in this run (.271): a difference of about .05, whose uncertainty from run to run is of the order of the .032 that two runs without a mask differ by, and a life 30,000 to 50,000 ticks behind.
2. **What is lost is the pace of a dreamed disc and, for the food, whole discs; not the heading.** Why is not known: the same deficit in the pace is what a younger life without a mask shows, so the mask may take something the pace needs, or it may only slow the life.
3. **The next frame hardly shows it.** Over the whole frame next-frame skill is level; inside the discs' pixels it is a little lower.
4. **A mask helps a young life.** In its first 60,000 ticks a masked life sees sooner, and with 3 x 3 patches dreams better by more than the yardstick (with one patch by less); the cost comes later.
5. **A mask belongs to the weights that lived with it** (one mask, W = 3). Weights that lived without a mask lose two thirds of the share they hold at dreamed tick 8 when read through one (.119 against .347), and weights that lived with one break down without it (.036 against .304). So the cost of a tube is not that of a narrower view at the exam, and a mask is not a thing to switch on for a cheap dream.
6. **As a way to a faster model the tube alone does not pay at the window of 16 ticks.** It costs the dream, and it saves nothing with W = 3 and a quarter of an update with W = 1. What it does give is memory: about half, and with W = 1 a window of 64 ticks on the card.
7. **An update grows with the window, not its square, when fewer earlier ticks are read.** That is built, tested and timed: with the tube 3.2 to 4.0 times faster at 32 ticks; alone, by these kernels, 1.55 times at 32 ticks and slower than full attention at 16. What it costs the dream is not known.
8. **The torus:** with W = 3 the poison's loss lies at the frame's edge, where a tube that does not wrap cannot follow a disc; for the food this is not read.

## Next, for the owner's word

No life is started without it.

1. **Thinned ticks alone, as a mask: one life** (no new code). A tube as wide as the frame (`attn_tube = 15`: every token of a tick) with `attn_ages = -1` (the ticks 1, 2, 4, 8 back). It asks the question the timing raised, apart from the tube: what does the dream lose when most earlier ticks are not read at all? If little, the saving is worth building as matrix products over whole ticks, at the price of a dense pair (2.2 times fewer pairs at 16 ticks, 3.5 at 32, 5.8 at 64; new code). My recommendation. Computed by the tube's kernels it costs about what full attention costs (42.5 ms an update at 16 ticks against 39.1; `timing/wide_tube_thinned.jsonl`): about 3.5 hours for 240,000 ticks alone on the RTX 4090.
2. **The tube with thinned ticks at a longer window** (no new code). W = 3 with the ticks 1, 2, 4, 8, 16 back at a window of 32 ticks runs at 16.4 ticks a second: 4.1 hours for 240,000 ticks alone on the RTX 4090, a fifth more than today's life. Does twice the window make up for what the tube and the thinning take? In vm-00144 the window of 16 ticks held the food for 5.5 dreamed ticks against 2.7 with 8. Its control, the same at 16 ticks, takes 2.0 hours.
3. **W = 5, the arm the plan named** (no new code; computed as a mask, 3.4 hours). It would say whether a wider tube closes the gap. It cannot save time at this window.
4. **Scores that would firm up this report, no new life:** the masked lives' second halves on a spare exam (3001: 24 scores, about 1.6 hours), and the lives' own world at every checkpoint of the last stretch (the reader scored one checkpoint an age).
5. Not proposed: a tube that wraps at the frame's edge. It would tell the model that this world is a torus.

## Limits

- **One seed, one run a life.** The two runs without a mask give the yardstick (.032 of the food held at dreamed tick 8 by a stretch of 60,000 ticks). The checkpoints of one life are not independent, so a standard error over checkpoints says how steady a difference is along the life, not how it would repeat in another run.
- **The runs without a mask were made by the code before this change** (vm-00144 on the RTX 4090, vm-00145 on the RTX 3090), the masked lives by stage 1's code (T3 on the RTX 4090, T1 on the RTX 3090). No life without a mask was run to its end with the changed code; that a model without a tube is unchanged rests on the tests, on one old checkpoint scored again and on the first 2,000 ticks of the life run again (section 8). T3's first four checkpoints were scored on the RTX 3090 and everything else on the RTX 4090 (in vm-00144 a checkpoint scored on the other card gave the same numbers).
- **One world.** The disc world slowed 4 times is a torus, and three quarters of the exam's food discs touch the frame's edge within the 16 ticks counted. In a world with walls the tube may cost otherwise. Not run: the court, the world not slowed, another window, W = 5, a model that acts (the move's predictor reads everything by design).
- **One exam.** The masked lives were scored on the working exam only, not on the spare exams that vm-00144 used beside it. The reader's draw of the exam's 16 worlds again is a partial stand-in. The lives' own world was scored by the reader at one checkpoint an age.
- **The counts of where the dream loses** (sections 4 and 5) were made after the lives, and their groups overlap. A split is read only against what the two runs without a mask differ by in it.
- **Stage 2 was timed on the RTX 4090 only,** with random frames and one model size. Its kernels are a first version (a warp a row and head), not tuned: "a gathered pair costs 2 to 3.3 dense pairs" is of these kernels. Its build for the RTX 3090 was run by the tests only.
- **`model.attn_ages` was tested and timed and never lived.**
- **The lives and every score of sections 1 to 6 used stage 1's library;** the scores of section 7 and the reader's used stage 2's. Stage 2 is held to stage 1 by the tests, on one scored checkpoint (the reader scored two more, on both cards: the same cases held) and on the first 2,000 ticks of one life.

## Reproduction

```bash
cd visual-motor-agent/00146-attention-tube
make lives                      # T3 on the RTX 4090, T1 on the RTX 3090 (3.5 hours alone on the RTX 4090; 6.9 on the RTX 3090, its first hour beside a scoring job)
make score                      # the exam at every 10,000 ticks of both lives (about 4 minutes a checkpoint alone on the RTX 4090)
make time CARD=1                # stage 2: the update and the dream step timed alone on the card
make test                       # the tube's tests, the ring's, the dream step's
```

- **The code the lives ran is not this commit's.** `info.json` of both lives names commit `ef2e4a5`, the last before this work; they ran with stage 1 as it stood uncommitted in the working tree, and its sources are kept in `exp_00146/src_stage1/`. This commit holds stage 2, which computes the same model (section 8).
- **Readings and tables:** `exp_00146/scratch/read146.py --all` (the plan's reading), `where146.py`, `edge146.py` (sections 4 and 5), `infer146.py` (section 7), `gen146.py` and `fill146.py` (the tables), `pairs146.py`, `stage2_146.py`, `fig146.py` (the pictures); all run from `dev/` with `CUDA_VISIBLE_DEVICES=`. They read the two runs without a mask from `exp_00144/OD4Mx_s1` and `exp_00145/OD4Mxx_s1`.
- **The numbers of this report counted again** from the scored files, the logs and the timing files by a script that shares no code with those above (`check146.py`, which reads the tables' cells out of this file): 1,366 checks, none failed (`exp_00146/scratch/checks146.txt`).
- **Tests:** the whole suite of `dev/` with the code of this commit, on the RTX 3090: 2,484 passed, 38 skipped, and the C++ unit tests pass. The six GPU test files also ran alone on the RTX 4090 (863 passed, 32 skipped). With stage 1 alone, before the lives: 2,396 passed, 36 skipped.
- **The profile** needs a library built with the timers: `nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -Xcompiler -fPIC -shared -DVM_PROF -o libvmcuda_prof.so src/vm_cuda.cu -lcublas`, then `VM_CUDA_LIB=$PWD/libvmcuda_prof.so ./venv/bin/python bench_attn.py --ctx 16 --tube 3 --prof --step-windows 0`.
- **Time a card alone.** Beside another job the profile's stages read as floors and an update as several times its time.

## Files

- `README.md`, `Makefile`, `images/` (`tube.png`, `lives.png`, `cost.png`).
- The plan: `../tasks/00159-attention-tube.md` (a dated copy from before the lives: `exp_00146/plan_before_lives.md`).
- Code: `dev/src/vm_agent.h` (`attn_tube`, `attn_ages`, `vm_attn_past`), `dev/src/vm_agent.cpp`, `dev/src/vm_cuda.cu` (the mask in the dense kernels and the ring; `k_tube_fwd`, `k_tube_bwd_rows`, `k_tube_bwd_keys`; `age_key_grad`), `dev/src/vm_cuda.h`, `dev/agent_lib.py`, `dev/cuda_lib.py` (`tube_dense`), `dev/reference/torch_reference.py` (`attn_past`, `attn_ages`), `dev/reference/text_dream.py` and `dev/letter_ce.py` (they refuse a tube model), `dev/bench_attn.py`, `dev/tests/test_attn_tube.py`, and the tube's cases in `dev/tests/test_ring.py`, `test_cuda_model.py`, `test_eval_dream.py`.
- Outputs: `~/data/research/visual-motor-agent/exp_00146/`: the lives `T3_s1`, `T1_s1` (checkpoints every 5,000 ticks, `metrics.jsonl`, the scores in `wm/`), `timing/` (three timings; the report quotes `alone_4090_v3.jsonl`, `profile_4090_v3.txt`, `life_tps_v3.txt`), `stage2/` (the T3 life's last checkpoint scored with stage 2), `src_stage1/`, `review_code/` (the code reader's report and scripts), `review/` (the report's reader: its scripts and scores), `infer/` and `nomask/` (sections 7 and 8), `scratch/` (the scripts above), `pilot/`.
