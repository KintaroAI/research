# vm-00149: one net both ways, a bottleneck state formed by backprop (task 00162, 2026-12-09; the owner's idea and
# word: "yes lets do this - agree with the plan - and lets use normal speed worlds").
#
# dev/both_ways.py: one net with one set of weights, run down from 4 frames (and an empty picture for the frame after
# them) to a state of 768 numbers and up from the state to those 4 frames and the next one.
#   N  never given a frame: the state is carried from tick to tick and changed only by the gradient of its painting's
#      error against the frames known so far (fast steps); the weights learn slowly; the down pass is never run.
#   S  the control: the same net, the state made by the down pass from the real frames, trained the ordinary way.
# The watched worlds at full speed: the discs (D) and the Breakout court played by a script (B). Lives of 60,000
# ticks, a checkpoint every 5,000 ticks, seed 1. With learning off a window of 4 frames becomes a state by `bounce`
# (the fast steps from an empty state, N's way) or by `down` (the down pass, S's way), and a dream is the up pass's
# next frame joining the window, again and again. Every score on the RTX 3090 (CARD=0).
#
#   make pilot                                       — the short lives of N (10,000 ticks) that set the fast steps:
#                                                      eta .03, .1, .3, 1 with 1 and 4 steps a tick; then 16 steps
#                                                      (eta .01, .03) and a usual size for each number (--each 1: eta
#                                                      .01, .03, .1 with 4 and 16 steps); two short lives of S as a mark
#   make pilot2                                      — the second pilot, lives of 20,000 ticks: does a setting hold?
#   make lives [SEED=1]                              — the four lives: ND, NB, SD, SB
#   make life ARM=ND SEED=1 CARD=1                   — one life
#   make score [ARMS="ND NB SD SB"] [SEED=1] CARD=0  — every checkpoint on the exam, the arm's own encoder
#   make cross [ARMS=...] CARD=0                     — the second half's checkpoints with the other encoder
#                                                      (N with down; S with bounce, by N's fast steps)
#   make things                                      — the things held in the pictures the lives kept (no GPU)
#   make video                                       — exp_00149/videos/: life_court.mp4, life_discs.mp4 (the lives as
#                                                      kept, N beside S) and off_court.mp4, off_discs.mp4 (learning
#                                                      off: the look's leaky checkpoints at 20,000 ticks going on
#                                                      with the weights frozen, 64 ticks of following and a dream
#                                                      of 16, four times over; needs the lives of the look with
#                                                      leaky units, exp_00149/pilot3/: see the README)
#   make test                                        — tests/test_both_ways.py (no GPU)

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00149
CARD ?= 1
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD)
T = $(G) OMP_NUM_THREADS=8 $(TORCH) both_ways.py
ARM ?= ND
ARMS ?= ND NB SD SB
SEED ?= 1
TICKS ?= 60000
# the fast steps of the lives that never see, set by the pilots (the task plan's rule): 16 steps a tick of .01, one
# usual gradient size for all the state's numbers (the only setting of the second pilot that held for 20,000 ticks in
# both worlds). The lives first started ran with ETA=0.03 EACH=1 and collapsed: they are kept in exp_00149/first/.
ETA ?= 0.01
BOUNCES ?= 16
EACH ?= 0
# an arm's world by the last letter of its name (D the discs, B the court), its options by the first
cfg = $(if $(filter %D,$(1)),configs/W1_discs.json,configs/W1_breakout.json)
set = $(if $(filter N%,$(1)),--sees 0 --eta $(ETA) --bounces $(BOUNCES) --each $(EACH),--sees 1)
other = $(if $(filter N%,$(1)),down,bounce)
parts = $(if $(filter %D,$(1)),regular course drift,regular course)
EVERY = $(shell seq 5000 5000 $(TICKS))
HALF = $(shell seq 35000 5000 $(TICKS))

.PHONY: pilot pilot2 lives life score cross things video test

pilot:
	mkdir -p $(OUT)/pilot
	cd $(DEV) && $(foreach w,breakout discs,$(foreach e,0.03 0.1 0.3 1,$(foreach b,1 4,\
	  env $(T) life --config configs/W1_$(w).json --seed 1 --steps 10000 --eta $(e) --bounces $(b) -o $(OUT)/pilot/N_$(w)_e$(e)_b$(b) > $(OUT)/pilot/N_$(w)_e$(e)_b$(b).log 2>&1 &))) wait
	cd $(DEV) && $(foreach w,breakout discs,$(foreach e,0.01 0.03,\
	  env $(T) life --config configs/W1_$(w).json --seed 1 --steps 10000 --eta $(e) --bounces 16 -o $(OUT)/pilot/N_$(w)_e$(e)_b16 > $(OUT)/pilot/N_$(w)_e$(e)_b16.log 2>&1 &) \
	  $(foreach e,0.01 0.03 0.1,$(foreach b,4 16,\
	  env $(T) life --config configs/W1_$(w).json --seed 1 --steps 10000 --eta $(e) --bounces $(b) --each 1 -o $(OUT)/pilot/N_$(w)_e$(e)_b$(b)_each > $(OUT)/pilot/N_$(w)_e$(e)_b$(b)_each.log 2>&1 &)) \
	  env $(T) life --config configs/W1_$(w).json --seed 1 --steps 10000 --sees 1 -o $(OUT)/pilot/S_$(w) > $(OUT)/pilot/S_$(w).log 2>&1 &) wait
	cd $(DEV) && $(PY) $(OUT)/scratch/pilot149.py

pilot2:
	mkdir -p $(OUT)/pilot2
	cd $(DEV) && $(foreach w,discs breakout,\
	  env $(T) life --config configs/W1_$(w).json --seed 1 --steps 20000 --eta 0.03 --bounces 16 -o $(OUT)/pilot2/N_$(w)_one_e0.03 > $(OUT)/pilot2/N_$(w)_one_e0.03.log 2>&1 & \
	  env $(T) life --config configs/W1_$(w).json --seed 1 --steps 20000 --eta 0.01 --bounces 16 -o $(OUT)/pilot2/N_$(w)_one_e0.01 > $(OUT)/pilot2/N_$(w)_one_e0.01.log 2>&1 & \
	  env $(T) life --config configs/W1_$(w).json --seed 1 --steps 20000 --eta 0.03 --bounces 16 --each 1 --leak 0.01 -o $(OUT)/pilot2/N_$(w)_each_e0.03_leak > $(OUT)/pilot2/N_$(w)_each_e0.03_leak.log 2>&1 & \
	  env $(T) life --config configs/W1_$(w).json --seed 1 --steps 20000 --eta 0.03 --bounces 16 --leak 0.01 -o $(OUT)/pilot2/N_$(w)_one_e0.03_leak > $(OUT)/pilot2/N_$(w)_one_e0.03_leak.log 2>&1 &) \
	  env $(T) life --config configs/W1_discs.json --seed 1 --steps 20000 --eta 0.03 --bounces 16 --each 1 -o $(OUT)/pilot2/N_discs_each_e0.03 > $(OUT)/pilot2/N_discs_each_e0.03.log 2>&1 & wait

lives:
	$(MAKE) life ARM=ND CARD=1 & $(MAKE) life ARM=NB CARD=1 & $(MAKE) life ARM=SD CARD=0 & $(MAKE) life ARM=SB CARD=0 & wait

life:
	mkdir -p $(OUT)
	cd $(DEV) && { [ -e $(OUT)/$(ARM)_s$(SEED)/ckpt_final.pt ] || env $(T) life --config $(call cfg,$(ARM)) --seed $(SEED) --steps $(TICKS) --save_every 5000 $(call set,$(ARM)) -o $(OUT)/$(ARM)_s$(SEED) > $(OUT)/$(ARM)_s$(SEED).log 2>&1; }

# score and cross do not make a score again that is there: after a change of the scoring code move the old files
# aside first (one stale score reached the report's tables that way and was found by its independent reader).
score:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(or $(STEPS),$(EVERY)),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$$(printf %08d $(s))_pair_work.json ] || env $(T) score $(OUT)/$(a)_s$(SEED) --step $(s) --parts $(call parts,$(a)) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true

cross:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(or $(STEPS),$(HALF)),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$$(printf %08d $(s))_$(call other,$(a))_work.json ] || env $(T) score $(OUT)/$(a)_s$(SEED) --step $(s) --encode $(call other,$(a)) --eta $(ETA) --bounces $(BOUNCES) --each $(EACH) --parts $(call parts,$(a)) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true

things:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) pred_show.py things $(foreach a,$(ARMS),$(OUT)/$(a)_s$(SEED))

# the videos (the owner, 2026-12-10: "is there a video?"). The frames of learning off on a card, the films with the
# project's python (the CUDA python has no mp4 writer).
LAB_N = "N: never given a frame (the state formed by backprop)"
LAB_S = "S: given real frames (the control)"
video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) pred_show.py video $(OUT)/NB_s$(SEED) $(OUT)/SB_s$(SEED) --every 60 --head 160 --cols 2 --labels $(LAB_N) $(LAB_S) -o $(OUT)/videos/life_court.mp4
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) pred_show.py video $(OUT)/ND_s$(SEED) $(OUT)/SD_s$(SEED) --every 60 --head 160 --cols 2 --labels $(LAB_N) $(LAB_S) -o $(OUT)/videos/life_discs.mp4
	cd $(DEV) && env $(G) OMP_NUM_THREADS=8 $(TORCH) $(OUT)/scratch/video149.py frames court pilot3/N_breakout_leaky 20000 && OMP_NUM_THREADS=16 $(PY) $(OUT)/scratch/video149.py film court -o $(OUT)/videos/off_court.mp4
	cd $(DEV) && env $(G) OMP_NUM_THREADS=8 $(TORCH) $(OUT)/scratch/video149.py frames discs pilot3/N_discs_leaky 20000 && OMP_NUM_THREADS=16 $(PY) $(OUT)/scratch/video149.py film discs -o $(OUT)/videos/off_discs.mp4

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_both_ways.py -q
