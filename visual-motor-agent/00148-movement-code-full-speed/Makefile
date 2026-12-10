# Makefile for experiment vm-00148-movement-code-full-speed
#
# Task 00161 (the owner, 2026-12-09, after vm-00147: "I suggest for now we return back 10 60k and full speed world - lets
# rerun experiment on that + using breakout world as well"). vm-00147's two arms, the transformer on rounded frame codes
# (dev/latent_wm.py --tokens 16 --levels 8) with and without the movement code, in the worlds at full speed: the disc
# world and the Breakout court played by a script, 60k ticks, a checkpoint every 5k ticks.
#   QD, QB   the rounded code alone (vm-00135's QD8 and QB8): the baseline            discs, court
#   MD, MB   with the movement code: --move 8 --move_gap 1 (the eye is given the frame one tick before and the frame
#            itself: between them a disc moves as far as between vm-00147's two frames 4 ticks apart in the world
#            slowed 4 times)
#   WD, WB   a control of the same width (mine): --code 72, the frame code 72 numbers a cell wide and no movement eye
# Seed 1 in two runs an arm (the second run's name begins with Y: YQD, YMD, ...) and seed 2 in one: 18 lives.
# Every checkpoint is scored on the exam with every number of a dreamed code at its most probable level (mode), and the
# six checkpoints of the second half (35k to 60k ticks) with dice as well (score --decode draw --dice 2). All scores on
# one card (a rounded code's dream differs with the card, vm-00136): as run, the RTX 3090 (CARD=0; the RTX 4090's memory
# was full with its 12 lives, and a score of a disc checkpoint takes 6 GB). The lives need a CUDA PyTorch: TORCH
# (~/venvs/vm-gpu/bin/python). GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID.
# Outputs go to ~/data/research/visual-motor-agent/exp_00148/.
#
# Usage:
#   make life ARM=MD SEED=1 CARD=1                   — one life on the card named
#   make lives                                       — the 18 lives, 12 on the RTX 4090 and 6 on the RTX 3090
#   make score [ARMS="QD MD"] [SEED=1] [STEPS="5000 ..."] CARD=0   — the exam at the life's ticks named (by default
#                                                      every 5k ticks); a score at hand is kept
#   make dice [ARMS="QD MD"] [SEED=1] [STEPS="..."] CARD=0 [DICE=2]   — the checkpoints named (by default 35k to 60k)
#                                                      dreamed with dice, into exp_00148/dice/throw<N>/
#   make long [ARMS="QB MB WB"] [SEED=1] CARD=0      — the court lives' long free dreams at 60k ticks (mode and dice)
#   make test                                        — tests/test_latent_wm.py, tests/test_drift.py (no GPU)

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00148
CARD ?= 1
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD)
T = $(G) OMP_NUM_THREADS=8 $(TORCH) latent_wm.py
ARM ?= MD
ARMS ?= QD YQD MD YMD WD YWD QB YQB MB YMB WB YWB
SEED ?= 1
TICKS ?= 60000
BASE = --tokens 16 --levels 8 --save_every 5000
MOVE = --move 8 --move_gap 1
WIDE = --code 72
# an arm's world by the last letter of its name (D the discs, B the court), its options by the letter before it
cfg = $(if $(filter %D,$(1)),configs/W1_discs.json,configs/W1_breakout.json)
set = $(if $(filter M% YM%,$(1)),$(MOVE),$(if $(filter W% YW%,$(1)),$(WIDE),))
parts = $(if $(filter %D,$(1)),regular course drift,regular course)
EVERY = $(shell seq 5000 5000 $(TICKS))
HALF = $(shell seq 35000 5000 $(TICKS))

DICE ?= 2
THROW = $(OUT)/dice/throw$(DICE)

.PHONY: lives life score dice long test

lives:
	$(MAKE) life ARM=QD SEED=1 CARD=1 & $(MAKE) life ARM=MD SEED=1 CARD=1 & $(MAKE) life ARM=WD SEED=1 CARD=1 & \
	$(MAKE) life ARM=YQD SEED=1 CARD=1 & $(MAKE) life ARM=YMD SEED=1 CARD=1 & $(MAKE) life ARM=YWD SEED=1 CARD=1 & \
	$(MAKE) life ARM=QB SEED=1 CARD=1 & $(MAKE) life ARM=MB SEED=1 CARD=1 & $(MAKE) life ARM=WB SEED=1 CARD=1 & \
	$(MAKE) life ARM=YQB SEED=1 CARD=1 & $(MAKE) life ARM=YMB SEED=1 CARD=1 & $(MAKE) life ARM=YWB SEED=1 CARD=1 & \
	$(MAKE) life ARM=QD SEED=2 CARD=0 & $(MAKE) life ARM=MD SEED=2 CARD=0 & $(MAKE) life ARM=WD SEED=2 CARD=0 & \
	$(MAKE) life ARM=QB SEED=2 CARD=0 & $(MAKE) life ARM=MB SEED=2 CARD=0 & $(MAKE) life ARM=WB SEED=2 CARD=0 & wait

life:
	mkdir -p $(OUT)
	cd $(DEV) && { [ -e $(OUT)/$(ARM)_s$(SEED)/ckpt_final.pt ] || env $(T) life --config $(call cfg,$(ARM)) --seed $(SEED) --steps $(TICKS) $(BASE) $(call set,$(ARM)) -o $(OUT)/$(ARM)_s$(SEED) > $(OUT)/$(ARM)_s$(SEED).log 2>&1; }

score:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(or $(STEPS),$(EVERY)),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$$(printf %08d $(s))_pair_work.json ] || env $(T) score $(OUT)/$(a)_s$(SEED) --step $(s) --parts $(call parts,$(a)) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true

dice:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(or $(STEPS),$(HALF)),\
	  { [ -e $(THROW)/$(a)_s$(SEED)/step_$$(printf %08d $(s))_draw_work.json ] || { mkdir -p $(THROW)/$(a)_s$(SEED) && env $(T) score $(OUT)/$(a)_s$(SEED) --step $(s) --decode draw --dice $(DICE) --parts $(call parts,$(a)) --out $(THROW)/$(a)_s$(SEED) >> $(THROW)/log_card$(CARD).txt 2>&1; }; } &&)) true

# the court's long free dreams (200 ticks from 32 starts) at the lives' end: the balls served and kept
long:
	cd $(DEV) && $(foreach a,$(filter %B,$(ARMS)),$(foreach d,mode draw,\
	  { mkdir -p $(OUT)/long/$(a)_s$(SEED) && env $(T) score $(OUT)/$(a)_s$(SEED) --step $(TICKS) --parts free --decode $(d) --dice $(DICE) --out $(OUT)/long/$(a)_s$(SEED) >> $(OUT)/long/log_card$(CARD).txt 2>&1; } &&)) true

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_latent_wm.py tests/test_drift.py -q
