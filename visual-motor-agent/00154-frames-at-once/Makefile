# Makefile for experiment vm-00154-frames-at-once
#
# Task 00168 (the owner, 2026-12-13, after asking how video models work: "can we try to train model to produce multiple
# frames at once? so as you say model attend between space and time?"; to the arms and the world: "do as you
# recommended"). The frame-code transformer (dev/latent_wm.py, the unrounded code, 16 tokens a frame, a window of 32
# frames) producing the future in four ways:
#   S    one frame at a time, fed back (vm-00134's AD16)
#   SD   the same, taught on its own dreamed steps                          --ahead 8   (vm-00138's FD8)
#   B    a block of 8 frames in one pass from the 24 before, from blanks    --block 8
#   BP   a block of 8 frames from noise, taught with noised codes           --block 8 --noise 1
#        read with 1 pass (BP) and with 4 passes (BP4: the same checkpoints, score --passes 4)
# and, added while those lives ran (the owner, 2026-12-13: "8 real in, 8 out, no blanks - yes lets add this arm as
# well"), the block given out at the places of the last 8 real frames, with no blank places:
#   R    from the same 24 past frames as B                                  --block 8 --echo 1
#   R8   from the last 8 frames alone: 8 real in, 8 out                     --block 8 --echo 1 --window 16
# and, on the finding of the code's independent reader (a block from blanks painted "the last frame held still" for the
# first 15k to 25k ticks of its life: a blank place was born too small for attention to match on), the two block arms
# again with their places born wide:
#   BW   as B                                                               --block 8 --wide 1
#   BPW  as BP, read with 1 pass (BPW) and with 4 (BPW4)                    --block 8 --noise 1 --wide 1
# The disc world with variety (configs/W1_discs.json --set env.renew=500, vm-00153), 60k ticks, a checkpoint every 5k,
# seeds 1 and 2, one run each: 16 lives. The lives need a CUDA PyTorch: TORCH (~/venvs/vm-gpu/bin/python). Cards: 0 the
# RTX 3090, 1 the RTX 4090 (under CUDA_DEVICE_ORDER=PCI_BUS_ID); S, SD, R and BW run on card 1, B, BP, R8 and BPW on
# card 0.
# Outputs go to ~/data/research/visual-motor-agent/exp_00154/.
#
# Usage:
#   make pilot                                   — every life for 3,000 ticks (exp_00154/pilot/)
#   make life ARM=B [SEED=1] [CARD=1]            — one life
#   make lives [SEEDS="1 2"] [ARMS="S SD B BP"]  — the lives, four a card
#   make score ARM=B [SEED=1] [CARD=1]           — one life at the checkpoints of the second half: the working exam
#                                                  with the project's standard numbers, then the working exam and the
#                                                  three spares read by both measures (scratch/exams154.py); ARM=BP
#                                                  and BPW also with 4 passes (kept as BP4, BPW4)
#   make scores                                  — the same for every life, four processes a card
#   make tables ; make images ; make video       — the report with its tables and the recount; its pictures; the film
#   make test                                    — tests/test_block.py and the model's other tests (no GPU)

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00154
SC = $(OUT)/scratch
ARM ?= B
ARMS ?= S SD B BP R R8 BW BPW
SEED ?= 1
SEEDS ?= 1 2
TICKS ?= 60000
SAVE ?= 5000
RENEW ?= 500
HALF = 35000 40000 45000 50000 55000 60000
STEPS ?= $(HALF)
EXAMS = work spare3001 spare3002 spare3003
# an arm's card, unless CARD is given: S and SD on the RTX 4090, B and BP on the RTX 3090. The pilot (seeds apart: four
# lives a card) ran S, B and BP at 16 ticks a second each on the 4090 and 8 on the 3090, and SD at 9 and under 5; a
# life with --ahead 8 costs nearly three plain ones, so the two SD lives go to the faster card.
CARD ?= $(if $(filter S SD R BW,$(ARM)),1,0)
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD)
T = $(G) OMP_NUM_THREADS=8 $(TORCH)
BASE = --tokens 16 --save_every $(SAVE) --set env.renew=$(RENEW)
set_S =
set_SD = --ahead 8
set_B = --block 8
set_BP = --block 8 --noise 1
set_R = --block 8 --echo 1
set_R8 = --block 8 --echo 1 --window 16
set_BW = --block 8 --wide 1
set_BPW = --block 8 --noise 1 --wide 1
run = $(OUT)/$(1)_s$(2)
SOURCE = `exp/vm-00154` (code: `visual-motor-agent/dev/`; the lives ran `dev/latent_wm.py` as kept in `exp_00154/src/`, in three copies: the first eight lives, the arms without blanks, and the mended block arms. Each later copy adds options and changes nothing an earlier life ran. The dream of several passes was mended before any score: section 9)
pad = $$(printf %08d $(1))

.PHONY: pilot lives life score scores tables images video test

pilot:
	mkdir -p $(OUT)/pilot
	$(MAKE) lives TICKS=3000 SAVE=1000 OUT=$(OUT)/pilot

lives:
	printf '%s\n' $(foreach s,$(SEEDS),$(foreach a,$(ARMS),$(a):$(s))) | xargs -P 8 -I{} sh -c 'x={}; $(MAKE) life ARM=$${x%%:*} SEED=$${x##*:}'

life:
	mkdir -p $(OUT)
	cd $(DEV) && { [ -e $(call run,$(ARM),$(SEED))/ckpt_final.pt ] || env $(T) latent_wm.py life --config configs/W1_discs.json --seed $(SEED) --steps $(TICKS) $(BASE) $(set_$(ARM)) -o $(call run,$(ARM),$(SEED)) > $(call run,$(ARM),$(SEED)).log 2>&1; }

# one life: the project's standard numbers of the working exam (RUN/wm/step_<N>_pair_work.json; with 4 passes in
# RUN/wm_p4/), then the four exams read by both measures (exp_00154/exams/<EXAM>/<LIFE>_<step>.npz and .json).
# What is at hand is kept.
score:
	cd $(DEV) && $(foreach s,$(STEPS),{ [ -e $(call run,$(ARM),$(SEED))/wm/step_$(call pad,$(s))_pair_work.json ] || env $(T) latent_wm.py score $(call run,$(ARM),$(SEED)) --step $(s) --parts regular drift >> $(call run,$(ARM),$(SEED)).wm.log 2>&1; } &&) true
	cd $(DEV) && $(foreach x,$(EXAMS),env $(T) $(SC)/exams154.py $(x) $(ARM)_s$(SEED) --steps $(STEPS) >> $(call run,$(ARM),$(SEED)).exams.log 2>&1 &&) true
	# the first half's checkpoints on the working exam (exp_00154/early/): when the life left holding the last frame still
	cd $(DEV) && env $(T) $(SC)/exams154.py work $(ARM)_s$(SEED) --steps 5000 10000 15000 20000 25000 30000 --out $(OUT)/early >> $(call run,$(ARM),$(SEED)).exams.log 2>&1
ifneq ($(filter BP BPW,$(ARM)),)
	cd $(DEV) && $(foreach s,$(STEPS),{ [ -e $(call run,$(ARM),$(SEED))/wm_p4/step_$(call pad,$(s))_pair_work.json ] || env $(T) latent_wm.py score $(call run,$(ARM),$(SEED)) --step $(s) --parts regular drift --passes 4 --out $(call run,$(ARM),$(SEED))/wm_p4 >> $(call run,$(ARM),$(SEED)).wm.log 2>&1; } &&) true
	cd $(DEV) && $(foreach x,$(EXAMS),env $(T) $(SC)/exams154.py $(x) $(ARM)_s$(SEED) --passes 4 --steps $(STEPS) >> $(call run,$(ARM),$(SEED)).exams.log 2>&1 &&) true
endif

# every life, four processes at once and no more: a scoring process holds 3 to 5 GB of a card, and six at once beside
# a life ran a 24 GB card out of memory here (three lives had to be scored again)
scores:
	printf '%s\n' $(foreach s,$(SEEDS),$(foreach a,$(ARMS),$(a):$(s))) | xargs -P 4 -I{} sh -c 'x={}; $(MAKE) score ARM=$${x%%:*} SEED=$${x##*:}'

# the report's tables (scratch/tables154.md, every number also in tables154.json), the recount by other code, the
# readings made on the report reader's findings (after154.md), the report built from its text and tables, and the
# check that every number of the report's prose stands in a table. SOURCE must hold no apostrophe.
tables:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/tables154.py --json $(SC)/tables154.json > $(SC)/tables154.md
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/check154.py $(SC)/tables154.json > $(SC)/checks154.txt && cat $(SC)/checks154.txt
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/after154.py > $(SC)/after154.md
	cd $(DEV) && $(PY) $(SC)/build154.py $(CURDIR)/README.md --source '$(SOURCE)'
	cd $(DEV) && $(PY) $(SC)/prose154.py $(CURDIR)/README.md

images:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/images154.py $(SC)/tables154.json $(CURDIR)/images

# the film: four stretches of a world no life has seen (spare seed 3001), every arm's dream beside the world (on the CPU)
video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 $(PY) $(SC)/video154.py -o $(OUT)/videos/frames_at_once.mp4 --starts 4

test:
	cd $(DEV) && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_block.py tests/test_block_more.py tests/test_echo_more.py tests/test_latent_wm.py tests/test_drift.py tests/test_renew.py -q
