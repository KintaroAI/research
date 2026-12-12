# Makefile for experiment vm-00151-x-net
#
# Task 00164 (the owner, 2026-12-11: "we need to have X type of network - where we have 2 inputs and 2 outputs for the
# model but one layer should be shared - the idea is to have some layer that encodes both - frame and movement - the
# question would be then - will it be able to restore movement if only frame is fed or vice versa").
# dev/x_net.py: two eyes (the frame; vm-00150's movement image, the trail with fade .8), their outputs added, one shared
# code of 8 x 8 x 32 numbers, two hands that paint a frame and a movement image from the code alone. A feeding is which
# inputs are given: both, the frame alone, the movement image alone.
#   X3   taught with every feeding (the owner's net)                           --feeds both frame move
#   X1   taught with both inputs only, and tested with one                     --feeds both
#   XF   a control: only ever given the frame                                  --feeds frame
#   XM   a control: only ever given the movement image                         --feeds move
#   XP   as X3, painting the next tick's frame and movement image              --feeds both frame move --ahead 1
# A life's name: its arm, its world's letter (D the discs, B the Breakout court played by a script) and its seed
# (X3D_s1). 60k ticks, a checkpoint every 5k ticks, seeds 1 and 2, one run each: 20 lives. One card (the RTX 3090,
# CARD=0). The lives need a CUDA PyTorch: TORCH (~/venvs/vm-gpu/bin/python). Outputs go to
# ~/data/research/visual-motor-agent/exp_00151/.
#
# Usage:
#   make pilot [JOBS=5]                         — every arm for 2,000 ticks in both worlds (exp_00151/pilot/)
#   make life ARM=X3D [SEED=1]                  — one life
#   make lives [JOBS=5] [SEED=1] [ARMS="..."]   — the ten lives of a seed, JOBS at once (and again with SEED=2)
#   make score ARMS="X3D" [SEED=1] [STEPS=...]  — the restoring on the working exam at the six checkpoints of the second
#                                                 half (a score at hand is kept)
#   make scores [SJOBS=4] [SEED=1]              — the same for every life of a seed, SJOBS at once (at most four)
#   make spares [SJOBS=4] [SEED=1]              — at 60,000 ticks: three exams of other discs and courts (spare seeds
#                                                 3001 to 3003), the life's own world after its end, and the last
#                                                 2,300 ticks the life has lived
#   make dreams [SJOBS=4] [SEED=1]              — the arm that predicts (XP): its dream on the exam at the six
#                                                 checkpoints, fed both and fed the movement image alone
#   make lived [SJOBS=4]                        — the last weights on stretches all through the lives' own ticks (the
#                                                 disc lives taught the frame alone, and X3 in the court)
#   make floors                                 — the court's yardsticks without a net (the working exam; no GPU)
#   make looks                                  — the disc world's yardsticks without a net, the paddle by the ticks its
#                                                 picture has stood, X3 with a faded movement image cut, X1 with a blank
#                                                 picture, where the painted frame's error lies
#   make tables                                 — the report's tables (scratch/tables151.txt), the recount from the
#                                                 arrays, and the report built from its text and tables
#   make images ; make video                    — the report's pictures; the films in exp_00151/videos/
#   make test                                   — tests/test_x_net.py (no GPU)

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00151
KEEP ?= /tmp/x_net_keep
CARD ?= 0
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD)
T = $(G) OMP_NUM_THREADS=4 $(TORCH) x_net.py
KINDS = X3 X1 XF XM XP
ARM ?= X3D
ARMS ?= $(foreach w,D B,$(foreach k,$(KINDS),$(k)$(w)))
SEED ?= 1
TICKS ?= 60000
JOBS ?= 5
SJOBS ?= 4
BASE = --save_every 5000 --compiled reduce-overhead
set_X3 = --feeds both frame move
set_X1 = --feeds both
set_XF = --feeds frame
set_XM = --feeds move
set_XP = --feeds both frame move --ahead 1
# an arm's world by the last letter of its name, its options by the name without that letter
cfg = $(if $(filter %D,$(1)),configs/W1_discs.json,configs/W1_breakout.json)
kind = $(patsubst %B,%,$(patsubst %D,%,$(1)))
set = $(set_$(call kind,$(1)))
parts = $(if $(filter %D,$(1)),regular course drift,regular course)
HALF = 35000 40000 45000 50000 55000 60000
SPARES = 3001 3002 3003
pad = $$(printf %08d $(1))

SC = $(OUT)/scratch
# the report's builder: the paragraph on the report's independent reading, and the report's source line
SOURCE = `exp/vm-00151` (code: `visual-motor-agent/dev/`; the lives ran `dev/x_net.py` as kept in `exp_00151/src/x_net_lives.py`; everything a life runs is the same text in the tagged file, and only the scoring was changed after, section 7)
BUILD ?= --review $(SC)/review151.txt --source '$(SOURCE)'
LIVED = X3D XFD XPD X3B
STRETCHES = 0 5000 10000 20000 30000 40000 50000 55000
GT = env $(G) OMP_NUM_THREADS=8 $(TORCH)

.PHONY: pilot lives life score scores spare spares dream dreams lived floors looks tables images video test

pilot:
	mkdir -p $(OUT)/pilot
	printf '%s\n' $(ARMS) | xargs -P $(JOBS) -I{} $(MAKE) life ARM={} TICKS=2000 OUT=$(OUT)/pilot BASE="--save_every 2000 --compiled reduce-overhead"

lives:
	printf '%s\n' $(ARMS) | xargs -P $(JOBS) -I{} $(MAKE) life ARM={}

life:
	mkdir -p $(OUT)
	cd $(DEV) && { [ -e $(OUT)/$(ARM)_s$(SEED)/ckpt_final.pt ] || env $(T) life --config $(call cfg,$(ARM)) --seed $(SEED) --steps $(TICKS) $(BASE) $(call set,$(ARM)) -o $(OUT)/$(ARM)_s$(SEED) > $(OUT)/$(ARM)_s$(SEED).log 2>&1; }

score:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(or $(STEPS),$(HALF)),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$(call pad,$(s))_restore_work.json ] || env $(T) score $(OUT)/$(a)_s$(SEED) --step $(s) --keep $(KEEP) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true

scores:
	printf '%s\n' $(ARMS) | xargs -P $(SJOBS) -I{} $(MAKE) score ARMS={}

spare:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach x,$(SPARES),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$(call pad,$(TICKS))_restore_exam$(x).json ] || env $(T) score $(OUT)/$(a)_s$(SEED) --step $(TICKS) --exam-seed $(x) --keep $(KEEP) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&) \
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$(call pad,$(TICKS))_restore_home.json ] || env $(T) score $(OUT)/$(a)_s$(SEED) --step $(TICKS) --set home --keep $(KEEP) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } && \
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$(call pad,$(TICKS))_restore_lived.json ] || env $(T) score $(OUT)/$(a)_s$(SEED) --step $(TICKS) --set lived --keep $(KEEP) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&) true

spares:
	printf '%s\n' $(ARMS) | xargs -P $(SJOBS) -I{} $(MAKE) spare ARMS={}

dream:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(or $(STEPS),$(HALF)),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$(call pad,$(s))_pair_work.json ] || env $(T) dream $(OUT)/$(a)_s$(SEED) --step $(s) --parts $(call parts,$(a)) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } && \
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$(call pad,$(s))_pair_work_move.json ] || env $(T) dream $(OUT)/$(a)_s$(SEED) --step $(s) --feed move --parts $(call parts,$(a)) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true

dreams:
	printf '%s\n' XPD XPB | xargs -P $(SJOBS) -I{} $(MAKE) dream ARMS={}

lived:
	cd $(DEV) && for seed in 1 2; do for a in $(LIVED); do for k in $(STRETCHES); do echo "$$a"_s$$seed $$k; done; done; done | xargs -P $(SJOBS) -L 1 sh -c '[ -e $(OUT)/$$0/wm/step_$(call pad,$(TICKS))_restore_lived$$1.json ] || env $(T) score $(OUT)/$$0 --step $(TICKS) --set lived --lived-from $$1 --keep $(KEEP) >> $(OUT)/$$0.wm.log 2>&1'

looks:
	cd $(DEV) && $(GT) $(SC)/floors151_discs.py $(OUT)/floors/disc_floors.json --keep $(KEEP)
	cd $(DEV) && $(GT) $(SC)/looks151.py $(OUT)/floors/looks.json --keep $(KEEP)

floors:
	cd $(DEV) && OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= $(PY) $(SC)/floors151.py $(OUT)/floors/court_floors.json --keep $(KEEP)

tables:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/tables151.py > $(SC)/tables151.txt
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/check151.py $(SC)/tables151.txt > $(SC)/checks151.txt && cat $(SC)/checks151.txt
	cd $(DEV) && $(PY) $(SC)/build151.py $(CURDIR)/README.md $(BUILD)

images:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/images151.py $(CURDIR)/images

video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && OMP_NUM_THREADS=8 $(PY) $(SC)/video151.py D -o $(OUT)/videos/x_discs.mp4
	cd $(DEV) && OMP_NUM_THREADS=8 $(PY) $(SC)/video151.py B -o $(OUT)/videos/x_court.mp4
	cd $(DEV) && OMP_NUM_THREADS=8 $(PY) $(SC)/video151.py D --arm XP -o $(OUT)/videos/x_discs_next.mp4

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_x_net.py -q
