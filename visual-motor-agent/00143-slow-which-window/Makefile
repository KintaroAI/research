# Makefile for experiment vm-00143-slow-which-window
#
# Task 00156 (the owner, 2026-12-01, to my proposal at the end of vm-00142: "do #1 and lest do #2"). No new code. The
# CNN that sees (vm-00140's CS) in the disc world slowed 4 times (env.slow = 4), seed 1, 240k ticks, with four windows:
#   CS4wx    8 frames 4 ticks apart (29 ticks; vm-00141's CS4w run long)        the owner's word
#   CS4Mx    16 frames, every tick (16 ticks)                                   the owner's word
#   CS4hx    8 frames 2 ticks apart (15 ticks)                                  mine
#   CS4Mhx   16 frames 2 ticks apart (31 ticks)                                 mine
# Beside them, run and scored in vm-00142 (exp_00142): CS4x (8 frames, every tick) and CS4Lx (32 frames, every tick),
# and vm-00140's CS not slowed in its two runs (exp_00142/CS_s1/wm, YCS_s1/wm).
# The exam reads the slowed world at every 4th world tick (wm_measures.Exam(fine=), Fine), so its numbers count in ticks
# of the world not slowed. GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID, under MPS; everything
# here ran on the RTX 4090, as vm-00142's lives. Outputs go to ~/data/research/visual-motor-agent/exp_00143/.
#
# Usage:
#   make lives [ARMS="CS4wx CS4Mx CS4hx CS4Mhx"]   — the lives named, together on one card
#   make score [ARMS=...] [STEPS="20000 ..."]      — the exam at the life's ticks named (by default at every checkpoint,
#                                                    10k ticks apart), 16 dreamed ticks of the world not slowed; a score
#                                                    at hand is kept
#   make home [ARMS=...]                           — each life's own world (64 starts) at its last tick
#   make homes [ARMS=...] [OLDARMS="CS4x CS4Lx"]   — the same own world dreamed by the five checkpoints before the last
#                                                    (190k to 230k ticks), of the four lives and of vm-00142's two (their
#                                                    scores into this experiment's folder); mine, added after the lives
#   make first                                     — vm-00141's CS4w at 10k, 30k and 50k ticks (it scored 20k, 40k and
#                                                    60k), into this experiment's folder
#   make test                                      — tests/test_dream_cnn.py, tests/test_watch.py, tests/test_drift.py
#
# The README's tables, its pictures and its counts were made by scratch scripts in exp_00143/scratch (not in the
# repository). So were the scores on the two exams of chosen food sizes (section 6 of the README; sizes143.py there:
# wm_measures.score with a ready exam of the spare seed 3001), which no target here makes.

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00143
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
CARD ?= 1
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) $(MPS)
T = $(G) OMP_NUM_THREADS=8 $(TORCH) dream_cnn.py
SEED ?= 1
SEES = --tok 0 --extra 0 --sees 1
SET_CS4wx = $(SEES) --stride 4
SET_CS4Mx = $(SEES) --window 16
SET_CS4hx = $(SEES) --stride 2
SET_CS4Mhx = $(SEES) --window 16 --stride 2
TICKS ?= 240000
LONG = 10000 20000 30000 40000 50000 60000 70000 80000 90000 100000 110000 120000 130000 140000 150000 160000 170000 180000 \
  190000 200000 210000 220000 230000 240000
ARMS ?= CS4wx CS4Mx CS4hx CS4Mhx
OLD = $(D)/exp_00142
OLDARMS ?= CS4x CS4Lx
LAST = 190000 200000 210000 220000 230000
HORIZON ?= 16
PARTS = --parts regular course drift --horizon $(HORIZON)

.PHONY: lives score home homes first test

lives:
	mkdir -p $(OUT)
	cd $(DEV) && ( $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s$(SEED)/ckpt_final.pt ] || $(T) life --config configs/W1_discs.json --seed $(SEED) --steps $(TICKS) --set env.slow=4 $(SET_$(a)) -o $(OUT)/$(a)_s$(SEED) > $(OUT)/$(a)_s$(SEED).log 2>&1; } & ) wait )

score:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(or $(STEPS),$(LONG)),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$$(printf %08d $(s))_pair_work.json ] || $(T) score $(OUT)/$(a)_s$(SEED) --step $(s) --set work $(PARTS) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true

home:
	cd $(DEV) && $(foreach a,$(ARMS),$(T) score $(OUT)/$(a)_s$(SEED) --set home --home-starts 64 --name home64 $(PARTS) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1 &&) true

homes:
	mkdir -p $(OUT) $(foreach a,$(OLDARMS),$(OUT)/$(a)_s$(SEED)/wm)
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(LAST),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$$(printf %08d $(s))_pair_home64.json ] || $(T) score $(OUT)/$(a)_s$(SEED) --step $(s) --set home --home-starts 64 --name home64 $(PARTS) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true
	cd $(DEV) && $(foreach a,$(OLDARMS),$(foreach s,$(LAST),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$$(printf %08d $(s))_pair_home64.json ] || $(T) score $(OLD)/$(a)_s$(SEED) --step $(s) --set home --home-starts 64 --name home64 $(PARTS) --out $(OUT)/$(a)_s$(SEED)/wm >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true

first:
	mkdir -p $(OUT)/CS4w_s$(SEED)/wm
	cd $(DEV) && $(foreach s,10000 30000 50000,\
	  { [ -e $(OUT)/CS4w_s$(SEED)/wm/step_$$(printf %08d $(s))_pair_work.json ] || $(T) score $(D)/exp_00141/CS4w_s$(SEED) --step $(s) --set work $(PARTS) --out $(OUT)/CS4w_s$(SEED)/wm >> $(OUT)/CS4w_s$(SEED).wm.log 2>&1; } &&) true

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_dream_cnn.py tests/test_watch.py tests/test_drift.py -q
