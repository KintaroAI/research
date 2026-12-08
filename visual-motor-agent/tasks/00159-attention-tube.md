# Task 00159: Masked Attention, a Tube Through the Past (experiment vm-00146)

**Date:** 2026-12-07
**Status:** Complete (2026-12-08; the owner's word of 2026-12-07: "I've added second video card and rebooted - lets do masking"). Both masked lives are "the tube costs" by the rule below; the masked pairs not computed give the same model and save little; the report: `../00146-attention-tube/README.md`. Added on the way (mine): `model.attn_ages` (only some earlier ticks read; timed, no life), the age key's gradient made cheap, existing checkpoints scored with the mask switched at the exam, and independent readings of the code and of the report.

## Context

The one watching transformer is slow where the slowed world needs it long: with a window of 16 ticks it has 1,392 tokens a window and runs at about 19 ticks a second alone on the RTX 4090 (vm-00144), a window 4 times longer ran 9.4 times slower (vm-00141), and 480,000 ticks took 17.6 hours on the RTX 3090 (vm-00145). Every token attends to every earlier token of the window, so the cost grows with the square of the window.

The owner asked (2026-12-07) whether attention can be decentralised: local parts and a third that sees a few chosen tokens, a mask in QKV "to break quadratic dependency", or competition. I answered that all three exist, that our four quarter transformers are one such system, and that I would start with a mask: it needs no new module. I described it as "the same tick, plus the same place at earlier ticks". The owner: "lets do masking".

**That mask does not fit our model as I described it** (found on reading the code before this plan, and told to the owner). Our model predicts a frame token by token: the token at slot k predicts the values of slot k + 1 (the last token of a tick predicts the next tick's body). With "same tick, same slot earlier", the token that predicts a patch can never see that patch's own past, nor anything later in the frame's row order at an earlier tick, at any depth: from (tick t, slot k) only (tick t' ≤ t, slot j ≤ k) can be reached. So the mask is built around what a token predicts.

## The mask

`model.attn_tube = W` (W odd, 1, 3, 5, ...; 0: off, the model unchanged). R = (W − 1) / 2.

- **The same tick: unchanged.** A token reads every token before it in its own tick.
- **Earlier ticks: a tube.** A token is about two things: what its slot holds, and what it predicts (the next slot). A token of slot q reads a token of slot k of an earlier tick only if
  - k is the body or the move (two tokens a tick, global), or
  - what q predicts is the move or the next body (the move's predictor must see the whole view, vm-00037; this also keeps the move token's own pass, the ring's and the instinct's candidates, exactly as it is), or
  - the cells of k, or the cells of what k predicts, lie within R cells (rows and columns) of the cells of what q predicts. A patch's cells are its own; a pyramid summary's are its block's.
- So in the past a token sees the place it is about to paint sharply (W x W patches around it, and the tokens that predicted them), and the rest of the frame only through the summaries that reach it: sharp near, coarse far. The whole-frame summary is read by every token.
- No wrap at the frame's edge (the model does not know a world is a torus).
- Refused with `attn_split`, `attn_win`, `uni_sum`, `sum_only`, `band_n`, `state`, `img_w`, and outside the universal model.

With `configs/W1_discs.json` (87 tokens a tick) the number of tokens a token reads at each earlier tick is counted once the table exists and put in the report (my estimate: about 22 of 87 with W = 3, about 8 with W = 1).

## Stage 1: the mask as a mask (the dream's quality)

The masked weights are set to zero; every pair is still computed, so nothing is saved yet. This answers first whether the dream suffers.

**Code** (`dev/`):

- `src/vm_agent.h`: the field `attn_tube` (checkpoint header slot 63), `vm_attn_past` (the table for earlier steps, [nt x nt]), `vm_attn_valid`.
- `src/vm_agent.cpp` (the CPU model) and `src/vm_cuda.cu` (the batched softmax, the short-block kernel, the ring's softmax): a key of the reader's own step is judged by the old table (none with the tube), a key of an earlier step by the new one. The ring is allowed with the tube.
- `reference/torch_reference.py`: `attn_past`, and the mask of the universal forward.
- `agent_lib.py`: the config field.

**Tests** (`tests/test_attn_tube.py`, and a config added to `tests/test_cuda_model.py`):

1. the table: hand-checked cells for W = 1 and W = 3 on an 8 x 8 grid with the pyramid; body, move and the whole-frame summary global; the move's predictors unrestricted;
2. what a token cannot see: in a one-layer model a change in a far patch of an earlier tick leaves a patch's prediction at the last tick unchanged, and changes it with the tube off; a change inside the tube changes it;
3. the CPU model's loss and gradients equal the PyTorch reference's; the CUDA model's equal the CPU model's;
4. the ring's step equals the full forward of the same window;
5. a checkpoint keeps the field; the refused combinations are refused;
6. with `attn_tube = 0` every existing test passes unchanged (the whole dev suite).

**Lives** (no change to the life's code): the one watching transformer, the disc world slowed 4 times, a window of 16 ticks, seed 1, 240,000 ticks, one run each, `online.pred_score = 1`, a checkpoint every 5,000 ticks: vm-00144's OD4Mx with the tube.

| Life | The mask | Card |
|---|---|---|
| T3 | `model.attn_tube = 3` (3 x 3 patches around the place predicted) | the RTX 4090 |
| T1 | `model.attn_tube = 1` (that patch alone, and the summaries) | the RTX 3090 |

**The baseline is at hand, in two runs:** vm-00144's OD4Mx and the first 240,000 ticks of vm-00145's OD4Mxx_s1 (the same life, seed 1), both scored at every checkpoint 10,000 ticks apart.

**Scored** as they were: every checkpoint 10,000 ticks apart on the exam of the slowed world (`wm_measures.py score --decode pair --parts regular course drift --horizon 16 --chunk 16`), numbers in ticks of the world not slowed.

**Few seeds first:** one seed, one run an arm. A second seed or run only for something worth confirming, with the owner's word.

## Readings, set before any life

**The numbers,** at each checkpoint, on the exam: the food held at dreamed tick 8 (the share within 2 px; the first number), the finer count of the ticks held, the food's heading and pace, the same for the poison, next-frame skill. From the logs: the life's own next tick, and the ticks a second.

**The stretches:** four stretches of six checkpoints (10k to 60k, 70k to 120k, 130k to 180k, 190k to 240k).

**The yardstick:** the two baseline runs differ by up to .032 in the food held at dreamed tick 8 by stretches of 60,000 ticks, and by .121 at one checkpoint (vm-00145). One checkpoint is not read.

For a masked life, on the first number:

- **"The tube costs":** in both stretches of the second half its mean is below the lower of the two baseline runs by more than .032.
- **"The tube gains":** in both it is above the higher of the two by more than .032.
- **"No difference read":** anything else. The report gives the four stretches of the three lives side by side, and the other numbers beside the first.

**T1 against T3:** the same rule between the two masked lives says whether the patches around the place predicted are needed (one run each: a difference under .032 is not read).

**The frame's edge** (after the lives, a scratch count on the scored files): the world is a torus and the tube does not wrap, so a disc that comes in over the frame's edge has no past in the tube. The exam's food discs that cross the frame's edge in the last 8 real ticks or the first 8 dreamed ones, against the others, in each masked life and in the baseline.

**What it decides:**

- T3 costs nothing that is read: stage 2 is worth building for it, and T1 says how narrow the tube may be.
- T3 costs and T1 costs more: the reach matters; the next arm is W = 5 (named here beforehand; the owner's word first).
- Both cost alike: something other than the tube's width is lost (the far past, or what the summaries carry); the report says what the counts show, and stage 2 waits.

**My expectations** (written before any life): T3 level with the baseline (no difference read), about one chance in two; ahead, one in four (the CNN, which is local, dreams better in this world, so a local reach may help); behind, one in four. T1 behind T3: three chances in five. The frame's edge is held worse with the tube than without.

## Stage 2: the pairs not computed (the saving)

Built while the lives run, in a copy of `dev/` (the lives load the library as it stands when they start).

- Attention in two parts: the same tick, a small dense block a tick (87 x 87); the past, for each token its short list of slots at each earlier tick. One softmax over both parts; the weights are stored for the allowed pairs only.
- **Held to stage 1:** the forward and every gradient equal the masked dense attention's to rounding (a test), on the configs of stage 1's tests.
- **Timed** (alone on a card, the update and the life): ticks a second and the card's memory with windows of 16, 32 and 64 ticks, with and without the tube, W = 1 and 3. What I expect from the profile of the dense update (it is bound by the size of the attention weights): about 2 times at a window of 16 and 2 to 3 times at 32; a window of 64 does not fit a card today and should with the tube.
- If stage 1 says the tube costs, stage 2 is still usable for any other table of this kind (W = 5, a limit on how far back the tube reaches); whether to finish it then is the owner's decision.

## Verification

- `make test` and `make pytest` in `dev/`; `tests/test_cuda_model.py`, `tests/test_ring.py`, `tests/test_attn_regions.py` and the new file on a free card.
- A pilot of 600 ticks for each masked life before the lives: it runs, the ring is on, the log's rows are complete, the ticks a second are noted.
- The numbers the report quotes are counted again from the scored files.
- An independent reading of the report before any finding goes to the owner.

## Deliverables

- The code and tests above; `visual-motor-agent/00146-attention-tube/` (README, Makefile, images); the README row and current state, `CLAUDE.md` (the option, pitfalls, costs), `ARCHITECTURE.md` section 15, the root tables.
- Outputs in `~/data/research/visual-motor-agent/exp_00146/`.
