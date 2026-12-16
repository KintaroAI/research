# Many frames at once (vm-00154 on)

Options, tools, results and pitfalls, by experiment. Find an entry and read only that part. The frame-code model itself (`latent_wm.py`: the eye, the hand, `--levels`, `--soft`, `--ahead`) is in `codes-cnn-slow.md`, its movement code in `masks-movement-state.md`.

## Contents

- A block of future frames in one pass (vm-00154)
- The block against the step-by-step dreamer at equal time (vm-00155)
- Predicting video four frames per grid (vm-00156)
- One frame per grid under joint training (vm-00157)
- Eight frames per grid with the GPUs swapped (vm-00158)
- Four and eight frames per grid over 240k ticks (vm-00159)
- Training on two predicted blocks (vm-00160)
- How far to predict in one pass (vm-00161)
- Refining the same forecast (vm-00162)
- A second decoder for changes between frames (vm-00163)
- Reconstructing before forecasting (vm-00164)
- Gradually increasing the forecast horizon (vm-00165)
- Spatial compression at a fixed latent and token count (vm-00166)
- Perturbing observations during training (vm-00167)
- Persistent tokens beside the observed clips (vm-00168)
- A second input for scripted camera motion (vm-00169)
- Interleaving two watched worlds (vm-00170)
- Breakout — Forecast length (vm-00171)
- Breakout — Correcting the same forecast (vm-00172)
- Breakout — A second decoder (vm-00173)
- Breakout — Reconstruction before prediction (vm-00174)
- Breakout — Gradual feedback (vm-00175)
- Breakout — Spatial compression (vm-00176)
- Breakout — Masking and noise (vm-00177)
- Breakout — Persistent tokens (vm-00178)
- Breakout — Camera commands (vm-00179)

## Entries

- **A block of future frames in one pass** (task 00168, vm-00154; the owner's idea of 2026-12-13, after asking how video models work: "can we try to train model to produce multiple frames at once? so as you say model attend between space and time?"; the disc world with variety, seeds 1 and 2, one run each: a look).
  - **`latent_wm.py life ... --tokens 16 --block H`** (0 by default: the model as it was, to the bit; the unrounded code only; refused with `--levels`, `--ahead`, `--move`). A window of T frames (32) is its first T − H frames, the past, and its last H, the block. The predictor is given the past frames' codes and H future places and gives the codes of all H future frames in one pass, each as a change from the last real frame's code (at birth: that frame held still). A future place is a learned blank token (`predictor.blank`) with its place in time and in the frame. A future place's tokens see every token of the past and of the block; a past frame's tokens see their own frame and earlier ones, never a future place (`Predictor.block_mask`, `ahead_block`). The past stands at the places in time just before the block's (a shorter past leaves the earliest places empty). Learning: the model's two errors on the H frames. The dream (`Model.block_codes`, `dream`): a block a pass; a longer dream goes on from the last T − H codes, real and dreamed (a seam every H ticks); a dream of 8 is the first 8 of a dream of 16.
    - **`--wide 1`** (with `--block`, not with `--echo`): the places in time and in the frame (`predictor.when`, `where`) are born with a spread of .5 (`WIDE`) in place of .02; nothing else is born otherwise. **Use it with every block from blanks:** without it a blank place is too small beside a real token (.06 against .70) for attention to tell places apart, and the block paints the last frame held still for the first 15,000 to 25,000 ticks of a life.
    - **`--noise 1`** (with `--block`): the future places are given the block's true codes with noise, x = z + sigma x noise, sigma drawn anew for every window evenly in its logarithm from `SIG_MIN` .02 to `SIG_MAX` 3 (in a share `PURE` .25 of the windows pure noise of the highest level and nothing of z), scaled by 1 / √(sigma² + `SIG_DATA`²), and the level's logarithm added to the blank token through `predictor.level`. **`score --passes P --out DIR`** (a folder of its own is required, and it cannot be RUN/wm): the dream in P passes; the first pass is given pure noise, the second the draft and that noise at the next level, each further one the draft with the noise that is left (`pass_levels`: from 3 down to `SIG_LAST` .05, evenly in the logarithm). One dream has one set of dice (a generator, number 0 unless given). The score file's `regular.passes` says the passes.
    - **`--echo 1`** (with `--block`, without `--noise`; the window at least twice the block; the owner: "8 real in, 8 out, no blanks"): no future places and no blank token. The block is given out at the places of the last H real frames (the j-th of them gives the j-th future frame); those frames' tokens see every token of the past, earlier frames their own frame and earlier ones. The model has exactly the parameters of the model without a block. `--window 16 --block 8 --echo 1` is 8 real frames in and 8 out; `--window 32` gives the 24 past frames a block from blanks has. A past shorter than H frames is filled up in front with its first frame.
    - **The log** of a block has `hold`, the code error of holding the last real frame, beside `code`: while the two are equal the block has learnt nothing.
  - **The arms** (`00154-frames-at-once/Makefile`: `make pilot`, `lives`, `life`, `score`, `scores`, `tables`, `images`, `video`, `test`; all `--tokens 16 --set env.renew=500`): S (none), SD (`--ahead 8`), BW (`--block 8 --wide 1`), BPW (`--block 8 --noise 1 --wide 1`; with 4 passes kept as BPW4), R (`--block 8 --echo 1`), R8 (`--block 8 --echo 1 --window 16`), and the first form of the block, B (`--block 8`) and BP (`--block 8 --noise 1`; BP4). A life's folder is `<ARM>_s<seed>`.
  - **Tools** (scratch scripts in `exp_00154/scratch/`, run from `dev/` with the CUDA python): `exams154.py EXAM LIFE ... [--passes 4] [--steps ...] [--out DIR]` (vm-00153's exam scoring for the frame-code model: every disc read by both measures at each dreamed tick; and the model's own zero: `next_still`, the next-frame skill of the last real frame repainted by the model's eye and hand, and `ratio_still`, the dream's squared error as a share of that frame's by dreamed tick; a dream of 4 passes is kept under the life's name with 4 after its arm); `tables154.py --json OUT` (the levels, the plan's verdicts with every checkpoint by itself, the split of the food discs into those that keep their course and those that turn, the dream tick by tick across the seam, the hold-still curves through each life); `check154.py`, `images154.py`, `video154.py`, `build154.py`, `prose154.py`.
    - `after154.py` (the readings made on the report reader's findings: SD against the block at twice the ticks; every verdict with a checkpoint left out, on the last three checkpoints and at the last alone; the course of a disc on all four exams and for both kinds; what is kept through the second block; where a disc is with 1 pass and with 4; the chance level of "found").
  - **Result** (a look: two seeds, one run each; seed 1 and seed 2; the food held within 2 px on the first exam, six checkpoints of the second half):
    - **the levels at dreamed tick 8:** S .262 and .309; SD .555 and .549; BW .501 and .506; BPW .477 and .509 with 1 pass and .414 and .462 with 4; R .454 and .475; R8 .376 and .573; the first form B .209 and .261; a straight line through the last two frames .635. At tick 16: S .048 and .072, SD .182 and .170, BW .131 and .124;
    - **by the plan's rule:** BW ahead of S and behind SD at both ticks (firm with any checkpoint left out); 4 passes behind 1 at tick 8; BPW not told apart from BW; R behind BW at tick 8 over six checkpoints, not told apart with the 35k or the 40k checkpoint left out, and level with it at 60k; R8 against R not told apart (the seeds point opposite ways);
    - **what the gain over S is:** being taught past the first tick. SD less S is .233 to .293 at tick 8, BW less S .172 to .239;
    - **at equal time** (a tick of SD costs 1.7 to 2.1 times a tick of the block; the first exam, single checkpoints): the block at twice SD's ticks is ahead at every pair (SD at 30k .461 and .314, the block at 60k .539 and .561);
    - **by the course of the disc** (the block less SD at tick 8, four exams): food that flies straight −.038 to +.028; food that turns −.097 to −.191; poison that flies straight +.097 to +.224; of the food held at tick 8 on a straight flight of 16 ticks the block keeps .312 to .392 to tick 16 and SD .418 to .472;
    - **the first form of the block from blanks** held the last frame still for its first 15k to 25k ticks (the dream's error as a share of holding still at tick 8: .945 and .734 at 20k ticks; mended .436 and .456; S .626 and .601);
    - **the passes:** at tick 16 a food disc is within 2 px in .121 and .127 of the frames with 1 pass and .082 and .108 with 4, and more than 4 px off in .414 and .407 and in .587 and .550; of the discs 1 pass has lost, 4 passes show about half, nearly all more than 4 px off;
    - **cost:** a life of 60k ticks 70 to 147 minutes as run (up to twelve lives on two cards); a score of a checkpoint on an exam 6 to 18 seconds.
  - **Video:** `exp_00154/videos/frames_at_once.mp4` (`make video`, on the CPU).
  - **Pitfalls.**
    - **A blank place must be large enough to be matched on.** A learned blank with places born at a spread of .02 sits beside tokens of .70: the block paints the last frame held still for 15k to 25k ticks. `--wide 1`, or an arm whose output places hold real tokens (`--echo 1`).
    - **A model's zero is its own repainted last frame, not the raw last frame.** A predictor that has learnt nothing scores about +.2 "against copying", because the hand's repainting beats the raw frame. Read a pilot by the dream's error as a share of holding the repainted frame still (`ratio_still` in `exams154.py`; `hold` beside `code` in a block's log): 1 means nothing learnt. The pilot of the first form ran 3,000 ticks and was read as alive.
    - **The log's "the picture" is dreamed tick 1, which a block learns last** (inside a block tick 1 has about a twelfth of tick 8's share of the loss).
    - **Compare at equal time as well as at equal ticks** when one arm costs more a tick (SD about twice): score the first-half checkpoints for it. Here the verdict turns round.
    - **A lead over a plain baseline is not a lead of the new mechanism** if the baseline lacks something else the new arm has (S is never taught past the first tick). Set the arm beside the baseline that has it (SD).
    - **"Found" has a high chance level:** a sharp food disc at an unrelated place is found in .436 of the cases, a poison disc in .664. Read where a disc is (within 2 px, 2 to 4, over 4, not found), not "found" alone.
    - **A dream of several passes is one throw of the dice,** it cannot beat the mean on a distance, and the two cards give different throws for one seed. Score several throws before reading a small difference.
    - **A verdict over six checkpoints can rest on one or two:** give it with each checkpoint left out, on the last three, and at the last alone (`after154.py`).
    - **Scoring: four processes a card and no more** (3 to 5 GB each for this model): six beside a life ran a card out of memory.
    - A Makefile's `SOURCE` text must hold no apostrophe (it is passed in single quotes).

- **The block against the step-by-step dreamer at equal time** (task 00169, vm-00155; the owner, 2026-12-14: "lets do 120k ticks"; seeds 1 and 2, one run each: a look). No new code in `dev/`.
  - **What was run** (`00155-block-at-equal-time/Makefile`: `make timing`, `full`, `util`, `life`, `score`, `sd`, `tables`, `images`, `video`, `test`): two lives of the block from blanks (`--tokens 16 --block 8 --wide 1 --set env.renew=500`) for 120,000 ticks, a checkpoint every 5,000 (`exp_00155/BW120_s<seed>`), each on a card of its own; scored from 55,000 ticks on four exams. Beside them vm-00154's two lives of SD (`exp_00154/SD_s<seed>`): 35k to 60k were scored there, 5k to 30k on the working exam in `exp_00154/early/`, and 15k to 30k on the three spares here (`make sd`). A pair at equal time is SD at T ticks beside the block at its last checkpoint not after ρ x T, ρ the cost of a tick of SD in ticks of the block.
  - **Tools** (scratch scripts in `exp_00155/scratch/`, run from `dev/`): `exams155.py` (exams154.py with `--runs DIR` for lives kept elsewhere); `tables155.py --json OUT` (the cost table, the pairs at three counts, the plan's verdicts with a pair left out, the block and SD through their lives, the straight line, where a disc is, the discs not found); `check155.py TABLES.json` (the same numbers counted again by other code); `after155.py --json OUT` (the readings made on the report reader's findings: the card's busy time, the cost with the card full, **the verdict at every count from 1 to 4.5**, the verdict at 2 with the block one checkpoint earlier and later and within other distances, the exams' worlds drawn again, each arm at its end, the rule to the letter, the line by the course of the disc); `full.sh CARD` (2 and then 4 lives of one arm at once on a card, 3,000 ticks each: the cost with the card full); `util.sh` (a life of 1,500 ticks of SD and of the block alone on each card with `nvidia-smi` sampled twice a second and the process's CPU seconds); `images155.py`, `video155.py`, `build155.py`, `prose155.py`.
  - **Result** (seed 1 and seed 2; the food held within 2 px, the mean of the pairs):
    - **the cost of a tick of SD in ticks of the block:** one life alone on a card 4.1 (RTX 4090) and 2.9 (RTX 3090); two lives of one arm on the card 3.0 and 1.9; four lives 2.3 and 1.9; vm-00154's lives as they ran 1.79 over the whole life (1.15 to 3.7 by stretch). Speeds alone: the block 49.4 and 34.7 ticks a second, SD 12.0 and 12.1, S 51.0 and 34.0, R 50.0 and 41.5. Under SD alone the card is busy .36 (RTX 4090) and .57 (RTX 3090) of the time and the process fills one CPU core: counted in the card's busy time a tick of SD is 2.6 and 2.0 ticks of the block;
    - **the verdict by the count** (the plan's rule on SD's second half): 1 behind; 1.25 to 1.9 not told apart; 2 ahead at dreamed tick 8 on three exams (seed 1 +.049, seed 2 +.096 as a mean of the four exams; seed 1's exams .078, .036, .029, .053); 2.1 not told apart; 2.2 on ahead on all four exams at tick 8; at tick 16 ahead from 2.4. At 2 the verdict is "not told apart" with the block one checkpoint earlier and within 2.5 px or more, "ahead" on four exams within 1 or 1.5 px, and "ahead" in .77 of 2,000 draws of the exams' worlds (.14 at 1.9, .99 at 2.3);
    - **at the costs of one life alone** the pairs reach SD's first 40,000 ticks only: the block higher by .141 to .248 at tick 8 at 2.9 and by .242 to .377 at 4.1; with every later checkpoint of SD beside the block's last one it stays ahead at both ticks;
    - **each arm at its end** (the block at 110k to 120k, SD at 50k to 60k): +.048 and +.083 at tick 8 (ahead by the rule, by .003 on the exam that decides), +.007 and +.062 at tick 16 (not told apart);
    - **at equal ticks** the block is behind (−.113 and −.035 at 60k as a mean of the four exams); it reaches SD's level of 60k ticks at 100k (seed 1) and 75k (seed 2), SD's best checkpoint on seed 2 at 90k;
    - **the block past 60k ticks:** +.145 and +.123 by 120k; seed 2 still rising, seed 1 level since 100k (+.011 over its last 20k);
    - **the straight line through the last two frames:** at tick 8 the block's last three checkpoints are over it in sum on all four exams (seed 1 by .015 to .045, seed 2 by .048 to .102), at tick 16 under it on seven of the eight; by the course of the disc: where a food disc keeps its course the line holds .986 to 1.000, the block .856 to .881, SD .751 to .786; where it turns the line .161 to .216, the block .376 to .483, SD .361 to .423;
    - **discs lost outright:** at its end the block's dream has lost .119 and .084 of the food discs by tick 16, SD's .042 and .054; the loss starts inside the first block (.009 and .011 gone by tick 8) with no jump at the join of two blocks;
    - **two runs of one block life** (this run and vm-00154's at 55k and 60k) differ by up to .064 on one exam and by .014 to .036 as a mean of the four exams, with the same sign at both checkpoints;
    - **cost:** the lives 40 and 59 minutes; a score of 14 checkpoints on four exams about 11 minutes a life; the timing runs about 10 minutes a card alone and 17 and 25 minutes with the cards full.
  - **Video:** `exp_00155/videos/block_at_equal_time.mp4` (`make video`: SD at 30k and 60k ticks, the block at 60k and 120k, beside the world).
  - **Pitfalls.**
    - **A cost of a tick is not one number.** One life alone on a card may be held back by one CPU core and the code's many small steps, with the card mostly idle (SD: 12 ticks a second on both cards). Time an arm alone and with the card full (`full.sh`), look at the card's busy share (`util.sh`), and say which count a verdict uses.
    - **Give an equal-time verdict at every count,** not at chosen ones (`after155.py`): here it turns between 1.9 and 2.2, where the counts of a full card lie.
    - **A verdict at its mark:** read it with the pairing shifted one checkpoint, within other distances than 2 px, and with the exams' worlds drawn again. Two runs of one life differ with the same sign from checkpoint to checkpoint, so a mean over checkpoints does not remove it.
    - **At a high count the pairs set one arm late in its life beside the other early in its own.** Say how far into the other's life the pairs reach, and give each arm at its end.
    - **"Over the straight line" in sum hides two halves.** On discs that keep their course the line is right by the way the split is made; a net is under it there and over it where discs turn.
    - **Do not score on a card on which a life is being timed alone** (SD's first half was scored on the RTX 3090 beside the block's seed 2 for five minutes).

### Reproducing the video experiments from vm-00156 onward

Use the experiment's source tag and its own Makefile. The tagged `dev/latent_wm.py` contains
the model and training loop. The Makefile specifies the command, seed, card and training duration.
The world is in `dev/world/`, the base config in `dev/configs/W1_discs.json` and the reader in
`dev/wm_measures.py`. The two environments on the training machine on 2026-12-15 used Python
3.12.3 and NumPy 2.5.4. Training used PyTorch 2.14.1+cu130 at `~/venvs/vm-gpu`. The CPU
environment at `dev/venv` used PyTorch 2.14.1+cpu, Pillow 13.0.0, Matplotlib 3.11.2,
imageio-ffmpeg 0.6.0 and pytest 9.1.1.

For a fresh repeat, keep `DATA` pointing at the earlier experiments and set `OUT` to a new
absolute directory. The archived weights, logs and evaluation files live outside Git.
Reproducing the comparisons requires the reference runs named in the Makefile. Training on
another system can change the resulting weights even with the same seeds.

- **[Predicting video four frames per grid](../00156-video-prediction/README.md)** (task 00170, vm-00156, 2026-12-15).
  - `latent_wm.py life --tokens 16 --block 8 --wide 1 --clip 4` groups the input channels and output channels in chronological order. Window and block sizes still count raw frames. Both must divide evenly into clips. Short histories repeat the first frame on the left. At zero residual the decoder loops the last reconstructed clip.
  - `--joint 1` lets the future pixel error train the eye on past inputs and the hand alongside the predictor. Both optimizers use the same forward pass. The code matching loss trains only the predictor. Defaults of `--clip 1 --joint 0` preserve old checkpoints. Both new options require a continuous block from blanks without noise.
  - `tests/test_clip.py` checks the gradient routes, chronological order, short histories, continuation, target isolation and checkpoint loading. CUDA runs log peak allocated tensor memory in bytes under `peak_bytes`.
  - `clip_eval.py` scores complete checkpoints against the original exam hashes. In follow mode it waits for the next log row after a save, or a successful exit marker. `clip_tables.py` uses vm-00154’s BW and SD readings and the new per-disc scores. `clip_check.py` recounts them with `wm_measures.hold_summary`. `clip_media.py` renders stills and a movie. `clip_cost.py` times the training loop alone and with four workers, and times one forecast alone. See the [Makefile](../00156-video-prediction/Makefile).
  - Four runs of 60k ticks, seeds 1 and 2. At tick 8 Clip joint held 58.1% of the food discs within 2 px, Clip 44.6%, BW 47.9% and SD 55.1%. Clip joint gained 20.9 and 6.1 percentage points over Clip, with a gain above three on each exam. At tick 16 seed 2 gained just 1.5 points. Leaving out 35k would change the decision there. The six checkpoints give an unresolved comparison. See [vm-00157](../00157-one-frame-joint/README.md) for the one-frame joint control.
  - Fewer tokens saved memory and raised throughput with four workers. Single-forecast latency barely changed. Be explicit about how many workers share a GPU and the number of frames allocated for replay when comparing memory. Data and video are under `exp_00156/`.

- **[One frame per grid under joint training](../00157-one-frame-joint/README.md)** (task 00171, vm-00157, 2026-12-15).
  - `latent_wm.py life --tokens 16 --block 8 --wide 1 --clip 1 --joint 1` uses BW's weights at birth. Only the future pixel loss adds a gradient to the encoder and decoder. Match the forecast horizon when checking GPU outputs. The same predicted grids can decode one grey level apart if the batch size changes.
  - `clip_eval.py --frame-joint` scores the new runs. Pass `--clips` with the path to vm-00156 to `clip_tables.py`, `clip_check.py` and `clip_media.py` to compare both training rules at one and four frames per grid. All runs use the same tick-8 and tick-16 frames from 16-tick forecasts.
  - Two 60k-tick runs. At tick 8 Frame joint held 16.3% and 55.4% of food on seeds 1 and 2, Clip joint 59.4% and 56.7%. The improvement on seed 2 fell below three points on every exam. Both the effect of compression with joint training and that of joint training with one frame per grid were unresolved at ticks 8 and 16.
  - `clip_motion.py` reruns the straight-path check on saved weights. At tick 8 on the working exam, detected food discs in Frame joint on seed 1 lagged 2.36 px and drifted sideways by 3.03 px on average. Both seeds chose the correct food direction on every matched pair. The cause of the split is unknown. Each seed had its own world and GPU. See [vm-00158](../00158-eight-frame-joint/README.md) for the one-frame repeat on the other cards. See the [Makefile](../00157-one-frame-joint/Makefile). Data and video are under `exp_00157/`.

- **[Eight frames per grid with the GPUs swapped](../00158-eight-frame-joint/README.md)** (task 00172, vm-00158, 2026-12-15).
  - `--clip 8 --block 8 --wide 1 --tokens 16 --joint 1` gives three observed grids and one predicted grid. The joint one-frame repeat and this model share a card per seed. Under PCI bus ordering, seed 1 now uses card 0 and seed 2 uses card 1.
  - `clip_eval.py --experiment 158` scores Swap and Eight. The control replays a complete reconstructed clip for Eight. Pass both `--frames` (vm-00157) and `--clips` (vm-00156) to the table, recount and media tools. The plots separate seeds. `clip_motion.py --swapped` checks straight paths and `clip_activity.py` reads variation across scenes at fixed locations. See the [Makefile](../00158-eight-frame-joint/Makefile).
  - At tick 8 the one-frame seed gap shrank from 39.0 to 11.6 points after swapping GPUs. It persisted on every exam. These repeats also changed GPU sharing. Eight frames per grid gained 7.8 points on seed 1 and lost 6.8 on seed 2 against the new one-frame runs, with 57% less peak tensor memory. Eight versus one remained unresolved at both horizons. Four versus eight spans different GPU assignments.
  - On seed 2 the eight-frame model gave the same rounded forecast for 256 different working starts at every 5k save from 5k to 20k. At 25k it gave 256 distinct clips without intervention. When a model seems stuck, check variation at each grid position across inputs. Different cells can have different values even if every scene has the same code. Data and video are in `exp_00158/`.

- **[Four and eight frames per grid over 240k ticks](../00159-long-clips/README.md)** (task 00173, vm-00159, 2026-12-15).
  - Four fresh runs with `--clip 4` or `--clip 8`, `--joint 1 --block 8 --tokens 16 --wide 1 --steps 240000 --save_every 10000`. Each seed shared a GPU between the two models. Earlier checkpoints omit optimizer, replay and world state. Compare within each new run using its 60k and 240k checkpoints.
  - `clip_eval.py --experiment 159` scores 24 checkpoints per run, including distinct rounded forecasts on the working exam. `long_clip_tables.py` computes the quarterly comparisons. `long_clip_check.py` recounts the stored readings. `long_clip_media.py` plots both seeds and compares the 60k and 240k forecasts on the same scenes as vm-00158. See the [Makefile](../00159-long-clips/Makefile) and `exp_00159/videos/clip_forecast.mp4`.
  - At tick 8, Four rose from 65.3% to 79.8% and Eight from 59.2% to 77.4%. At tick 16, Four rose from 23.9% to 40.4% and Eight from 18.6% to 39.3%. In the last quarter Eight trailed on seed 1 and caught up on seed 2. Neither model led consistently. Four had the higher mean. The final quarter beat the first for both models but the change from the third quarter was unresolved.
  - On seed 2 both models gave one rounded clip across the working exam at 10k. Four gave 256 different clips by 20k and Eight by 30k. Near a rounding boundary even tiny changes from CPU to GPU arithmetic can change the count. Also check variation before rounding with `clip_activity.activity`.

- **[Training on two predicted blocks](../00160-two-blocks/README.md)** (task 00174, vm-00160, 2026-12-15).
  - With `--joint 1`, `--two_blocks 1` feeds the first forecast's grids into the second call with full gradients. Mode 2 gives the real first block to the second call in training. The default 0 keeps single-block training. Both new modes add one block to the sampled training span and leave the model's context unchanged. See the [Makefile](../00160-two-blocks/Makefile).
  - `clip_eval.py --experiment 160` scores Feed and Teacher every 5k ticks. `two_block_tables.py` compares them at 35k–60k, with Four from vm-00159 at the shared 10k intervals for context. `two_block_check.py` checks the replay digest, inputs and weights, then recounts the saved measurements. `two_block_media.py` uses the same four scenes as vm-00159. `two_block_pixels.py` repeats the pixel check on all open exams. Data and video are under `exp_00160/`.
  - At 35k–60k, Feed had lower second-block RMSE than Teacher on both seeds, all four exams and all six saves. The pooled reduction was 6.2%. Tick-16 food accuracy gained 3.7 percentage points on seed 1 and lost 3.1 on seed 2. Both methods produced nearly constant forecasts on seed 2 through the 15k save, with 256 distinct clips by 20k.
  - Keep positional accuracy and image error separate. Teacher sees a real first block in training, so its training loss alone gives no comparison of free forecasts. Both methods advance time on the second call. The earlier noise model in vm-00154 could revise a draft at the same time positions. Four, Feed and Teacher cannot.

- **[How far to predict in one pass](../00161-forecast-length/README.md)** (task 00175, vm-00161, 2026-12-15).
  - Keep 24 observed frames with `--clip 4 --joint 1 --tokens 16 --wide 1`. Use `--block` 4, 8 or 16 and `--window` 28, 32 or 40. Names here describe prediction length. Eight is the architecture called Four in vm-00159.
  - `forecast_eval.py` rolls out 100 frames on four open exams, using batches of 64 on CPU. `--follow` waits for a closed checkpoint. Each compressed per-disc record has a JSON marker with its digest. `forecast_tables.py` pairs the last six saves, `forecast_check.py` independently recounts them, `forecast_report.py` formats the report tables and `forecast_media.py` makes matched figures and a movie. `forecast.mk` supplies the common targets.
  - The position score and pixel RMSE can favor different forecast lengths. At +16 Sixteen missed 31.2% of food discs. Interpret the long-horizon RMSE alongside the movie.
  - At +16, predicting 16 frames at once placed 10.3% of food discs within two pixels, compared with 19.9% for blocks of eight and 20.9% for blocks of four. The paired comparisons remained unresolved across seeds. Keep the eight-frame forecast as the reference.

- **[Refining the same forecast](../00162-iterative-refinement/README.md)** (task 00176, vm-00162, 2026-12-16).
  - `refine_wm.py --passes 2` or `--passes 4` counts the initial draft. The model uses the existing input projection to encode each draft. Transformer calls share weights. Code and pixel losses are averaged over passes with the full gradient through earlier drafts.
  - `clip_train.py` loads the model and shares the training options. `forecast_train.mk` pairs the two seeds on different GPUs. `forecast_eval.py --passes` limits every block in the rollout. Compare exits of the same checkpoint to isolate the effect of extra calls.
  - At +16, the four-pass model rose from 7.0% at one pass to 18.6% at two and 20.0% at four. Four passes beat a direct 16-frame prediction there. That comparison also changes the block length and the number of times the model feeds itself.
  - The four-pass model improved its own +8 forecast from 38.3% to 60.0% on pass two and 60.3% on pass four. A separate one-pass model reached 60.3%. The extra work gave no consistent advantage over that baseline at +8 or +16.

- **[A second decoder for changes between frames](../00163-second-decoder/README.md)** (task 00177, vm-00163, 2026-12-16).
  - `decoder_wm.py --target change` or `--target repeat` adds a second decoder after initializing the shared model. Reconstruct frames 2–32 on this branch and train on all eight predicted frames. Each extra loss carries weight 0.5.
  - The change target is `(1 + x[t] - x[t-1]) / 2`. It covers the transition across the observation boundary. At inference the regular decoder alone reads the predicted grids. A second image target controls for additional weights and an extra learning signal. The two signals can differ in scale.
  - Predicting frame changes with a second decoder gave 19.5% food position accuracy at +16. A second image decoder gave 20.6% and the original single decoder 19.9%. The ranking switched across seeds. Keep the single decoder for the reference model.

- **[Reconstructing before forecasting](../00164-pretrain/README.md)** (task 00178, vm-00164, 2026-12-16).
  - `pretrain_wm.py --after adapt` or `--after freeze` trains the encoder and decoder on reconstruction through tick 10,000. The transformer learns on ticks 10,001–60,000. Freeze holds the decoder weights fixed while letting pixel gradients reach the transformer.
  - Equal initial weights and inputs did not give identical encoder and decoder weights at 10k. To isolate the switch itself, branch twice from one saved optimizer, model, replay, world and random state. Compare early variation with `forecast.npz` fields `unique` and `spread` alongside the position score.
  - Keep training the encoder and decoder. After reconstruction pretraining, continuing to adapt them reached 60.4% at +8 and freezing them reached 42.8%. Joint training from the beginning reached 60.3%. The pretrained runs began forecasting from different learned weights.

- **[Gradually increasing the forecast horizon](../00165-progressive/README.md)** (task 00179, vm-00165, 2026-12-16).
  - `progressive_wm.py --curriculum ramp` trains one block for 60k ticks and then gradually increases two-block updates. `--curriculum always` trains both from the first full window. Feedback uses predicted codes and carries gradients. `make reference` rescores the historical vm-00159 Four model as Single.
  - `--resume` uses `state_00060000.pt` or `state_00120000.pt` with the matching configuration and a fresh output directory. `progressive_check.py` verifies the replay draws and optimizer counts. Keep the training state alongside the small evaluation checkpoints.
  - Introducing feedback gradually reached 29.0% food position accuracy at +16, compared with 20.7% for feedback from the start and 29.8% for one-block training. The lead over immediate feedback held in three of six omissions. The gradual schedule lowered pixel error versus one block.

- **[Spatial compression at a fixed latent and token count](../00166-spatial-compression/README.md)** (task 00180, vm-00166, 2026-12-16).
  - `grid_wm.py --grid_size 2` uses pixel shuffle to spread each cell over four tokens. `--grid_size 8` uses pixel unshuffle to group four cells per token. Every clip has 1,024 values feeding 16 transformer tokens of width 64.
  - The transformer starts with the same weights across designs. The encoder and decoder change in depth, width, grouping and receptive field. Their individual parameter counts are within 0.18% of Eight. Attribute differences to the full designs.
  - Keep the 4 × 4 grid. At +16 it placed 19.9% of food discs within two pixels. The 2 × 2 model reached 2.2% and trailed on both seeds. The 8 × 8 model reached 16.8% and its comparison with 4 × 4 changed direction by seed.

- **[Perturbing observations during training](../00167-input-regularization/README.md)** (task 00181, vm-00167, 2026-12-16).
  - `regular_wm.py --perturb mask` zeros individual observed tokens with probability 1/16. `--perturb jitter` adds Gaussian noise of standard deviation 0.05. Apply to the observed history and residual base only. Both evaluate cleanly with a deterministic single pass.
  - `make probe` uses `regular_probe.py` to perturb only the six initial grids. It shares masks and offsets across both seeds and all models. At 60k, masking the test input cost 1.3 points at +8 for Mask and 16.8 for Eight, averaged over seeds. `probe.npz` stores per-disc results and `probe.md` reports changes from clean.
  - Masking 1 in 16 observed tokens during training improved clean position accuracy from 60.3% to 65.6% at +8 and from 19.9% to 24.6% at +16. Both seeds cleared the threshold, including all six checkpoint omissions. This is a candidate for a longer run.

- **[Persistent tokens beside the observed clips](../00168-persistent-tokens/README.md)** (task 00182, vm-00168, 2026-12-16).
  - `memory_wm.py --memory carry` updates 16 recurrent tokens across the available clips. Recent resets before its last six grids. Both train on 72 frames, reconstructing the whole sample and hiding a random suffix of the history for half the forecasts in expectation. The live model keeps four phases of the recurrent state.
  - `make probe` and `make probe-check` compare the eighth forecast after each gap, exchange or reset states after 32 and 64 missing frames, and check whether the two paired clips exchange exactly. `memory_media.py` draws the paired examples from archived checkpoints and verifies them against the probe records.
  - After gaps of 8 and 16, Single forecasting through the gap beat explicit missing inputs with Carry. Whole-scene similarity and object positions answer different questions. A nearly blank picture can have low pixel error.
  - After 32 missing frames, carried memory kept some information about the scene. At 120k its image was closer to its own future 58.7% of the time, falling to 50% after reset. Both recurrent models placed zero food discs within two pixels. Predicted feedback alone reached 2.0% over six saves.

- **[A second input for scripted camera motion](../00169-camera-input/README.md)** (task 00183, vm-00169, 2026-12-16).
  - `camera_wm.py life --commands 1` adds a two-layer movement encoder to the wide joint clip model. It embeds four ordered commands and a presence bit for each grid, with independent 1/8 window dropout. `--commands 0` suppresses the contribution. The model sees the command plan to the end of the block, including +104 when reading +100.
  - `camera_eval.py` scores the moving scene and a paired left/right continuation. Undo the exact wrapped camera offset before reading positions. `camera_check.py` checks replay, command sequences, scores and paired controls. `camera_media.py` makes the movie and figures.
  - Use `camera_diagnostic.py OUT` to repeat the additional 120k check for white frames and wrong-scene hits. A bright field can match the shape at the true location even on a different copy. Check pixel range alongside both position readers.
  - When told how the camera would move, the model located 38.9% of food discs eight ticks ahead, versus 8.4% without the channel and 10.5% with it withheld at evaluation. The +16 result was unresolved. One seed produced nearly white long forecasts that fooled the position reader.

- **[Interleaving two watched worlds](../00170-two-worlds/README.md)** (task 00184, vm-00170, 2026-12-16).
  - `worlds_train.py --schedule` trains one Eight model on two streams. Mixed alternates individual ticks starting with Breakout. Sequence trains on the court first, then the discs. Each stream has its own frame history and replay. The model receives no world label. The optimizer continues through the switch.
  - `worlds_eval.py` compares both models with Sequence’s pre-switch court checkpoints and vm-00159 Four on discs. `worlds_check.py` verifies the stream hashes, replay, initial weights and scores. `worlds_media.py` makes both movies and the court retention figure. Only the endpoint matches all three methods for ticks seen in each world.
  - Alternating worlds let one model forecast both. At 240k it located 84.0% of balls and 28.1% of food discs at +16. Switching entirely from the court to discs took ball accuracy from 86.4% at the switch to zero at every later exam checkpoint.

- **[Breakout — Forecast length](../00171-court-length/README.md)** (task 00185, vm-00171, 2026-12-16).
  - `court.mk` pairs the Discs procedures with `configs/W1_breakout.json` and `auto_lag=6`. The court observer receives only the pixels. `world/breakout_world.py` preserves the lag history and random state across restarts. See `tests/test_breakout_resume.py`.
  - `court_eval.py`, `court_tables.py` and `court_check.py` use eligible whole, active balls. A straight line also requires the ball visible on both input frames. The paddle and pixel error can look good long after the model has lost the ball.
  - `court_media.py` makes the matching plots and movies. `court_pair_media.py` shows both worlds at 60k. `court_compare.py` reads the two sets of decisions and checks the pair names and offsets. [Cross-world results](forecast-worlds.md) collect the matched changes.
  - Eight frames per pass located 56.0% of Breakout balls at +16, versus 8.5% for sixteen frames. Both seeds favored Eight. Four reached 53.7% and the seeds disagreed. Eight remains the reference for both worlds.

- **[Breakout — Correcting the same forecast](../00172-court-refinement/README.md)** (task 00186, vm-00172, 2026-12-16).
  - `refine_wm.py --passes 2` or `--passes 4` reuses the same transformer for all estimates. At evaluation the same exit is used on every block. `court_media.py` can show QuadFirst, QuadSecond and Quad together when pointed at the same set of runs.
  - The model’s first pass can improve with multi-pass training. Separate the comparison between trained models from the comparison between exits. These runs match world ticks but have different compute costs.
  - Training with four passes raised Breakout ball accuracy at +16 from 56.0% to 70.5%. Stopping that trained model after its first pass gave 70.8%. On Discs, later passes improved the draft but the final score matched the one-pass reference.

- **[Breakout — A second decoder](../00173-court-decoder/README.md)** (task 00187, vm-00173, 2026-12-16).
  - `decoder_wm.py --target change` uses the scaled signed frame difference. `--target repeat` uses a duplicate image target and the same additional parameter count. Both add auxiliary reconstruction and prediction errors with weight 0.5. The main decoder supplies all scored forecasts.
  - The slow start of one Repeat run dominated the average. Check the paired learning curves before interpreting a large difference between auxiliary losses.
  - An extra decoder for frame changes reached 63.5% ball accuracy at +16, compared with 56.0% for one decoder. It gained 17.1 points on one seed and lost 2.1 on the other. Neither world showed a consistent gain.

- **[Breakout — Reconstruction before prediction](../00174-court-pretrain/README.md)** (task 00188, vm-00174, 2026-12-16).
  - `pretrain_wm.py --after adapt` starts joint updates at tick 10,001. `--after freeze` trains the predictor alone with fixed image weights after that point. Both pretrained models start with identical weights by seed, but their independent reconstructions yield different 10k image weights.
  - Check per-seed accuracy alongside clip counts. A varied output can still omit the ball. Seed 2 of Adapt only recovered varied clips at the last save and still failed at +8 and +16.
  - Freezing the image encoder and decoder after 10k reconstruction ticks gave zero ball hits at +8 on Breakout, versus 72.9% for joint training from the start. Continuing joint training after pretraining worked on only one seed.

- **[Breakout — Gradual feedback](../00175-court-feedback/README.md)** (task 00189, vm-00175, 2026-12-16).
  - `progressive_wm.py --curriculum ramp` and `--curriculum always` alternate 32- and 40-frame training windows or always use 40. The loss on the second block backpropagates through the first. `progressive_check.py` verifies replay, optimizer counts and the schedule. State files at 60k and 120k include the delayed paddle’s history.
  - Single follows the court-only prefix of Sequence from vm-00170 via `reference_s1` and `reference_s2`. Rescore only the first 120k with `court_eval.py` and retain the original 240k archive for verification.
  - Gradual feedback beat feedback from the first update at +8 in both worlds. At +16 on Breakout it reached 83.5% versus 76.7% for immediate feedback and 80.3% for ordinary training. Neither +16 difference cleared the two-seed rule.

- **[Breakout — Spatial compression](../00176-court-grid/README.md)** (task 00190, vm-00176, 2026-12-16).
  - `grid_wm.py --grid_size 2` or `--grid_size 8` uses a fixed permutation between the native grid and the transformer. Each four-frame clip retains 1,024 values and 16 tokens. Changing the native grid changes the convolutional architecture too.
  - An accurate paddle and many distinct forecasts can coexist with a missing ball. Coarse missed 71.2% of balls at +16 while placing 92.7% of paddles correctly.
  - The 2 × 2 grid lost accuracy in both worlds at fixed latent size. Breakout ball accuracy at +16 fell from 56.0% on 4 × 4 to 19.0% on 2 × 2. The 8 × 8 grid reached 54.4%, with no consistent advantage over 4 × 4.

- **[Breakout — Masking and noise](../00177-court-regularization/README.md)** (task 00191, vm-00177, 2026-12-16).
  - `regular_wm.py --perturb mask` zeroes each observed token with probability 1/16 in training. `--perturb jitter` adds Gaussian noise per value. Reconstruction and targets stay clean. Ordinary inference is unchanged.
  - `court_perturb.py` applies fixed paired draws to the initial six grids at 60k and compares each score with the same model’s clean predictions. The probe pools eligible starts, while the main table gives each exam equal weight. A smaller effect at the last save leaves the size of the long-run gain open.
  - Hiding one in sixteen observed tokens on average during training improved clean +16 accuracy from 56.0% to 72.1% on the Breakout ball and from 19.9% to 24.6% on food discs. The +8 and +16 leads in both worlds survived every checkpoint omission.

- **[Breakout — Persistent tokens](../00178-court-memory/README.md)** (task 00192, vm-00178, 2026-12-16).
  - `memory_wm.py --memory carry` updates 16 recurrent tokens from the whole history. `--memory recent` rebuilds them from the last six grids. In `court_memory.py` the gap is additional to 64 observations. The comparison with Single uses predicted grids through the gap and differs in training and architecture.
  - The scene test at 120k compares the full predicted image with two futures. With 32 missing frames, Carry still places most paddles but few balls. Check target-specific scores even when whole-scene preferences and swap tests are strong.
  - `court_memory_media.py` verifies the recurrent clip hashes and Single’s pixel errors against two possible futures before drawing the gap panels.
  - After 32 missing frames, carried memory located 71.1% of paddles but just 1.1% of balls at +40. Rolling the model’s predictions forward instead reached 39.8% on the ball. The recurrent state still identified the correct scene 90.8% of the time at 120k.

- **[Breakout — Camera commands](../00179-court-camera/README.md)** (task 00193, vm-00179, 2026-12-16).
  - `camera_wm.py` uses ordered movement vectors and a presence flag with the court stream. `court_camera.py` removes the known wrapped shift before checking ball eligibility and positions. `court_camera_check.py` verifies camera scripts, input streams, scores and blind controls. `court_camera_media.py` shows the paired branches and the position scores.
  - The paired image comparison can succeed on the walls alone. Check the ball and paddle separately. The [comparison across worlds](forecast-worlds.md) and `court_overview.py` summarize the nine paired experiments. vm-00170 supplies the separate two-world study.
  - With camera commands the forecast favored the correct view every time in the left/right test. On ordinary moving views it located 92.2% of paddles but only 2.6% of balls at +8. The ball comparison was unresolved. Across the 19 experiments, training with masked tokens improved clean +8 and +16 accuracy on both worlds.
