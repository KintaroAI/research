# Makefile for experiment vm-00142-slow-longer-life
#
# Task 00155 (the owner, 2026-12-01, to my proposal at the end of vm-00141: "yes lets do #1 and #2"). No new code. The
# CNN that sees (vm-00140's CS) in the disc world slowed 4 times (env.slow = 4), seed 1:
#   YCS4, YCS4L    a second run of vm-00141's CS4 (a window of 8 ticks) and CS4L (32 ticks), 60k ticks
#   CS4x, CS4Lx    the same two lives for as much world time as the life not slowed has at 60k ticks: 240k ticks
# A long life's first 60k ticks are the same life as the short one, so at 20k, 40k and 60k ticks there are three runs
# of each (vm-00141's in exp_00141, the second run, the long life). Beside them, at as much world time: vm-00140's CS not
# slowed in its two runs of seed 1 (exp_00140/CS_s1, YCS_s1) at 10k to 60k ticks.
# The exam reads the slowed world at every 4th world tick (wm_measures.Exam(fine=), Fine), so its numbers count in ticks
# of the world not slowed. GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID, under MPS; everything
# here ran on the RTX 4090, as vm-00141's CNN lives. Outputs go to ~/data/research/visual-motor-agent/exp_00142/.
#
# Usage:
#   make lives [ARMS="YCS4 YCS4L CS4x CS4Lx"]   — the lives named, together on one card (19 and 76 minutes)
#   make score [ARMS=...] [STEPS="20000 ..."]   — the exam at the life's ticks named (by default at every checkpoint, 10k
#                                                 ticks apart), 16 dreamed ticks of the world not slowed; a score at
#                                                 hand is kept
#   make home [ARMS=...]                        — each life's own world (64 starts) at its last tick
#   make base                                   — vm-00140's CS and YCS not slowed at 10k to 60k ticks of their lives
#   make first                                  — vm-00141's CS4 and CS4L at 10k, 30k and 50k ticks (it scored them at
#                                                 20k, 40k and 60k), into this experiment's folder
#   make test                                   — tests/test_dream_cnn.py, tests/test_watch.py, tests/test_drift.py
#
# The README's tables, its two pictures and the counts of its section 7 (the drift that the dreamed discs of a kind
# share; the life's own discs' velocity from its world run again) were made by scratch scripts in exp_00142/scratch
# (gen142.py, common142.py, recent142.py, drift142.py, more142.py, curves142.py, driftfig142.py; not in the repository).

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00142
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
CARD ?= 1
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) $(MPS)
T = $(G) OMP_NUM_THREADS=8 $(TORCH) dream_cnn.py
SEED ?= 1
SEES = --tok 0 --extra 0 --sees 1
SET_YCS4 = $(SEES)
SET_YCS4L = $(SEES) --window 32
SET_CS4x = $(SEES)
SET_CS4Lx = $(SEES) --window 32
TICKS_YCS4 = 60000
TICKS_YCS4L = 60000
TICKS_CS4x = 240000
TICKS_CS4Lx = 240000
SHORT = 10000 20000 30000 40000 50000 60000
LONG = $(SHORT) 70000 80000 90000 100000 110000 120000 130000 140000 150000 160000 170000 180000 190000 200000 210000 220000 \
  230000 240000
STEPS_YCS4 = $(SHORT)
STEPS_YCS4L = $(SHORT)
STEPS_CS4x = $(LONG)
STEPS_CS4Lx = $(LONG)
ARMS ?= YCS4 YCS4L CS4x CS4Lx
HORIZON ?= 16
PARTS = --parts regular course drift --horizon $(HORIZON)

.PHONY: lives score home base first test

lives:
	mkdir -p $(OUT)
	cd $(DEV) && ( $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s$(SEED)/ckpt_final.pt ] || $(T) life --config configs/W1_discs.json --seed $(SEED) --steps $(TICKS_$(a)) --set env.slow=4 $(SET_$(a)) -o $(OUT)/$(a)_s$(SEED) > $(OUT)/$(a)_s$(SEED).log 2>&1; } & ) wait )

score:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(or $(STEPS),$(STEPS_$(a))),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$$(printf %08d $(s))_pair_work.json ] || $(T) score $(OUT)/$(a)_s$(SEED) --step $(s) --set work $(PARTS) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true

home:
	cd $(DEV) && $(foreach a,$(ARMS),$(T) score $(OUT)/$(a)_s$(SEED) --set home --home-starts 64 --name home64 $(PARTS) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1 &&) true

base:
	mkdir -p $(OUT)/CS_s$(SEED)/wm $(OUT)/YCS_s$(SEED)/wm
	cd $(DEV) && $(foreach r,CS YCS,$(foreach s,10000 20000 30000 40000 50000 60000,\
	  { [ -e $(OUT)/$(r)_s$(SEED)/wm/step_$$(printf %08d $(s))_pair_work.json ] || $(T) score $(D)/exp_00140/$(r)_s$(SEED) --step $(s) --set work $(PARTS) --out $(OUT)/$(r)_s$(SEED)/wm >> $(OUT)/$(r)_s$(SEED).wm.log 2>&1; } &&)) true

first:
	mkdir -p $(OUT)/CS4_s$(SEED)/wm $(OUT)/CS4L_s$(SEED)/wm
	cd $(DEV) && $(foreach r,CS4 CS4L,$(foreach s,10000 30000 50000,\
	  { [ -e $(OUT)/$(r)_s$(SEED)/wm/step_$$(printf %08d $(s))_pair_work.json ] || $(T) score $(D)/exp_00141/$(r)_s$(SEED) --step $(s) --set work $(PARTS) --out $(OUT)/$(r)_s$(SEED)/wm >> $(OUT)/$(r)_s$(SEED).wm.log 2>&1; } &&)) true

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_dream_cnn.py tests/test_watch.py tests/test_drift.py -q
