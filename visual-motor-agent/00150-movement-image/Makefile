# Makefile for experiment vm-00150-movement-image
#
# Task 00163 (the owner, 2026-12-10: "is there a way to have one frame and one movement image of a size of a frame that
# somehow shows the movement of the objects - you know how edge detector detects edges"; "I think it worth to start with
# CNN as you suggested - for one frame plus one movement - we predict next frame and next movement right?").
# The CNN that sees (dev/dream_cnn.py --sees 1 --tok 0 --extra 0, vm-00140's CS) given one frame and one movement image
# in place of its window of 8 frames. The movement image is fixed arithmetic on the frames, signed, in -1 .. 1:
# M(t) = I(t) - A(t-1), A a fading average of the frames so far; one step: M(t+1) = I(t+1) - I(t) + fade x M(t).
#   F8   the last 8 frames (the baseline)                                    --window 8
#   F2   the last 2 frames (what a frame and its difference hold)            --window 2
#   FD   one frame and its difference (fade 0)                               --window 1 --move_img 1
#   FT   one frame and its trail (fade .8)                                   --window 1 --move_img 1 --fade 0.8
#   FP   one frame and its trail, the next trail painted by the net too      --window 1 --move_img 1 --fade 0.8 --move_out 1
# In a dream FD and FT compute the next movement image from the dreamed frame; FP feeds back the one it painted.
# An arm's name ends with its world (D the discs, B the Breakout court played by a script); the second run's name begins
# with Y. 60k ticks, a checkpoint every 5k ticks; seed 1 in two runs an arm (20 lives) and, added before any arm was
# scored, seed 2 in one (10 lives: two runs of one seed are near-copies). Every checkpoint is scored on the exam (pair,
# 32 dreamed ticks). One card (the RTX 3090, CARD=0; the RTX 4090 was taken out on 2026-12-10). The lives need a CUDA
# PyTorch: TORCH (~/venvs/vm-gpu/bin/python). Outputs go to ~/data/research/visual-motor-agent/exp_00150/.
#
# Usage:
#   make pilot [JOBS=5]                              — every arm for 2,000 ticks in both worlds (exp_00150/pilot/)
#   make life ARM=FTD [SEED=1]                       — one life
#   make lives [JOBS=5] [ARMS="F8D YF8D ..."]        — the 20 lives, JOBS at once
#   make score ARMS="F8D FTD" [STEPS="35000 ..."]    — the exam at the life's ticks named (by default every 5k ticks);
#                                                      a score at hand is kept
#   make scores [SJOBS=4] [ARMS=...] [STEPS=...]     — the same, SJOBS lives at once (at most four scoring processes)
#   make lives SEED=2 ARMS="F8D F2D FDD FTD FPD F8B F2B FDB FTB FPB"   — seed 2, one run an arm (and make scores the same way)
#   make looks                                       — the looks at the checkpoints of the second half (no new life): three
#                                                      exams of other discs and courts (spare seeds 3001 to 3003), the lives'
#                                                      own worlds, the painted arm dreamed with its trail computed and the gap
#                                                      between painted and computed, the trail arm with its trail rounded and
#                                                      built from its last 2 to 8 real frames only, the soft dream, the centre
#                                                      rule, the exam's food discs by size
#   make tables                                      — the report's tables (scratch/tables150.txt), the recount from the
#                                                      arrays, and the report built from its text and tables
#   make images ; make video                         — the report's pictures; the films in exp_00150/videos/
#   make test                                        — tests/test_dream_cnn.py (no GPU)

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00150
CARD ?= 0
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD)
T = $(G) OMP_NUM_THREADS=4 $(TORCH) dream_cnn.py
ARM ?= FTD
KINDS = F8 F2 FD FT FP
ARMS ?= $(foreach w,D B,$(foreach k,$(KINDS),$(k)$(w) Y$(k)$(w)))
SEED ?= 1
TICKS ?= 60000
JOBS ?= 5
SJOBS ?= 4
BASE = --sees 1 --tok 0 --extra 0 --save_every 5000
set_F8 = --window 8
set_F2 = --window 2
set_FD = --window 1 --move_img 1
set_FT = --window 1 --move_img 1 --fade 0.8
set_FP = --window 1 --move_img 1 --fade 0.8 --move_out 1
# an arm's world by the last letter of its name, its options by the name without that letter and the second run's Y
cfg = $(if $(filter %D,$(1)),configs/W1_discs.json,configs/W1_breakout.json)
kind = $(patsubst Y%,%,$(patsubst %B,%,$(patsubst %D,%,$(1))))
set = $(set_$(call kind,$(1)))
parts = $(if $(filter %D,$(1)),regular course drift,regular course)
EVERY = $(shell seq 5000 5000 $(TICKS))

ONE = $(foreach w,D B,$(foreach k,$(KINDS),$(k)$(w)))
SC = $(OUT)/scratch
# every life as its folder's name: seed 1's two runs and seed 2
ALL = $(foreach w,D B,$(foreach k,$(KINDS),$(k)$(w)_s1 Y$(k)$(w)_s1 $(k)$(w)_s2))
DISCS = $(filter %D_s1 %D_s2,$(ALL))
FPS = $(filter FP% YFP%,$(ALL))
FTDS = $(filter FTD% YFTD%,$(ALL))
HALF = 35000 40000 45000 50000 55000 60000
GT = env $(G) OMP_NUM_THREADS=4 $(TORCH)
# the report's builder: the paragraph on the report's independent reading, and the report's source line
SOURCE = `exp/vm-00150` (code: `visual-motor-agent/dev/`; the lives ran `dev/dream_cnn.py` as the tag holds it but for three small faults in options not used here, mended after the lives: section 9)
BUILD ?= --review $(SC)/review150.txt --source '$(SOURCE)'
pad = $$(printf %08d $(1))

.PHONY: pilot lives life score scores looks tables images video test

pilot:
	mkdir -p $(OUT)/pilot
	printf '%s\n' $(foreach w,D B,$(foreach k,$(KINDS),$(k)$(w))) | xargs -P $(JOBS) -I{} $(MAKE) life ARM={} TICKS=2000 OUT=$(OUT)/pilot

lives:
	printf '%s\n' $(ARMS) | xargs -P $(JOBS) -I{} $(MAKE) life ARM={}

life:
	mkdir -p $(OUT)
	cd $(DEV) && { [ -e $(OUT)/$(ARM)_s$(SEED)/ckpt_final.pt ] || env $(T) life --config $(call cfg,$(ARM)) --seed $(SEED) --steps $(TICKS) $(BASE) $(call set,$(ARM)) -o $(OUT)/$(ARM)_s$(SEED) > $(OUT)/$(ARM)_s$(SEED).log 2>&1; }

score:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(or $(STEPS),$(EVERY)),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$$(printf %08d $(s))_pair_work.json ] || env $(T) score $(OUT)/$(a)_s$(SEED) --step $(s) --parts $(call parts,$(a)) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true

scores:
	printf '%s\n' $(ARMS) | xargs -P $(SJOBS) -I{} $(MAKE) score ARMS={}

# the looks, one process after another (each skips what is there; the scripts are in exp_00150/scratch/)
looks:
	cd $(DEV) && $(GT) $(SC)/spare150.py 3001 $(ALL)
	cd $(DEV) && $(foreach l,$(FPS),$(foreach s,$(HALF),\
	  { [ -e $(OUT)/fp_computed/$(l)/step_$(call pad,$(s))_pair_work.json ] || $(GT) $(SC)/painted150.py feed $(OUT)/$(l) $(s) $(OUT)/fp_computed/$(l); } && \
	  { [ -e $(OUT)/$(l)/wm/step_$(call pad,$(s))_painted_gap.json ] || $(GT) $(SC)/painted150.py gap $(OUT)/$(l) $(s); } &&)) true
	cd $(DEV) && $(foreach l,$(FTDS),$(foreach s,$(HALF),\
	  { [ -e $(OUT)/mech/rounded/$(l)/step_$(call pad,$(s))_pair_work.json ] || $(GT) $(SC)/mech150.py rounded $(OUT)/$(l) $(s) $(OUT)/mech/rounded/$(l); } &&)) true
	cd $(DEV) && $(foreach l,$(FTDS) FTB_s1 YFTB_s1 FTB_s2,$(foreach s,$(HALF),\
	  { [ -e $(OUT)/mech/cut/$(l)/step_$(call pad,$(s))_pair_work.json ] || $(GT) $(SC)/mech150.py cut $(OUT)/$(l) $(s) $(OUT)/mech/cut/$(l); } &&)) true
	cd $(DEV) && $(foreach l,F8D_s1 F8D_s2 F2D_s1 F2D_s2 FDD_s1 FDD_s2 FTD_s1 FTD_s2,$(foreach s,$(HALF),\
	  { [ -e $(OUT)/mech/soft/$(l)/step_$(call pad,$(s))_mean_work.json ] || { mkdir -p $(OUT)/mech/soft/$(l) && $(GT) dream_cnn.py score $(OUT)/$(l) --step $(s) --decode mean --parts regular course drift --out $(OUT)/mech/soft/$(l); }; } &&)) true
	cd $(DEV) && $(GT) $(SC)/centre150.py $(DISCS)
	# counted again after the report's independent reading: two more exams, the trail arm shown only its last 3, 4, 6, 8
	# real frames, its trail rounded to 8, 16, 32 grey levels, the painted trail's gap where the trail is nothing and
	# where it is something, every disc life on its own world, the exam's food discs in three groups of size
	cd $(DEV) && $(GT) $(SC)/spare150.py 3002 $(ALL)
	cd $(DEV) && $(GT) $(SC)/spare150.py 3003 $(ALL)
	cd $(DEV) && $(GT) $(SC)/recount150_run.py warm $(FTDS)
	cd $(DEV) && $(GT) $(SC)/recount150_run.py round $(FTDS)
	cd $(DEV) && $(GT) $(SC)/recount150_run.py gap $(FPS)
	cd $(DEV) && $(GT) $(SC)/recount150_run.py home $(DISCS)
	cd $(DEV) && OMP_NUM_THREADS=8 $(PY) $(SC)/size150.py

tables:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/tables150.py > $(SC)/tables150.txt
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/check150.py $(SC)/tables150.txt > $(SC)/checks150.txt && cat $(SC)/checks150.txt
	cd $(DEV) && $(PY) $(SC)/build150.py $(CURDIR)/README.md $(BUILD)

images:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/images150.py $(CURDIR)/images

video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && OMP_NUM_THREADS=8 $(PY) $(SC)/video150.py D -o $(OUT)/videos/movement_discs.mp4 --starts 4
	cd $(DEV) && OMP_NUM_THREADS=8 $(PY) $(SC)/video150.py B -o $(OUT)/videos/movement_court.mp4 --starts 4

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_dream_cnn.py -q
