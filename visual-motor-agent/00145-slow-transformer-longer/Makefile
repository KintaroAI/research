# Makefile for experiment vm-00145-slow-transformer-longer
#
# Task 00158 (the owner, 2026-12-02, to my proposal at the end of vm-00144: "#2 lets do that as well (480k ticks)"). No
# new code. The one watching transformer (configs/W1_discs.json) in the disc world slowed 4 times (env.slow = 4), a
# window of 16 ticks (model.ctx = 16), 480k ticks, a checkpoint every 5k ticks:
#   OD4Mxx_s2   seed 2                 the owner's word     the RTX 4090, alone
#   OD4Mxx_s1   seed 1                 mine                 the RTX 3090, beside the scoring
# Every checkpoint 10k ticks apart is scored on the exam, which reads the slowed world at every 4th world tick
# (wm_measures.Exam(fine=), Fine), so its numbers count in ticks of the world not slowed. GPUs: 0 = RTX 3090,
# 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID, under MPS. Outputs go to ~/data/research/visual-motor-agent/exp_00145/.
#
# Usage:
#   make life SEED=2 CARD=1                        — one life on the card named (seed 2 alone on the RTX 4090: about 7 hours)
#   make lives                                     — both lives, each on its own card
#   make score [SEEDS="2 1"] [STEPS="20000 ..."] [CARD=0]  — the exam at the life's ticks named (by default every 10k
#                                                    ticks), 16 dreamed ticks of the world not slowed; a score at hand is kept
#   make home [SEEDS="2 1"] [HOMES="120000 ..."] [CARD=0]  — each life's own world (64 starts) dreamed by the checkpoints
#                                                    named (after the life has ended)
#   make test                                      — tests/test_watch.py, tests/test_drift.py
#
# While the lives ran, a scratch script (exp_00145/scratch/follow145.sh) called these targets for each checkpoint as it
# appeared, the seed-2 life's first.

DEV = ../dev
PY = ./venv/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00145
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
CARD ?= 0
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) $(MPS)
ARM = OD4Mxx
SEED ?= 2
SEEDS ?= 2 1
TICKS ?= 480000
LONG = $(shell seq 10000 10000 $(TICKS))
HOMES ?= 120000 240000 360000 480000
HORIZON ?= 16
PARTS = --parts regular course drift --horizon $(HORIZON)

.PHONY: lives life score home test

lives:
	$(MAKE) life SEED=2 CARD=1 & $(MAKE) life SEED=1 CARD=0 & wait

life:
	mkdir -p $(OUT)
	cd $(DEV) && { [ -e $(OUT)/$(ARM)_s$(SEED)/ckpt_final.bin ] || env $(G) $(PY) lifetime.py --config configs/W1_discs.json --seed $(SEED) --set name=$(ARM) --set env.slow=4 --set online.steps=$(TICKS) --set online.pred_score=1 --set model.ctx=16 --set online.save_every=5000 -o $(OUT)/$(ARM)_s$(SEED) > $(OUT)/$(ARM)_s$(SEED).log 2>&1; }

score:
	cd $(DEV) && $(foreach sd,$(SEEDS),$(foreach s,$(or $(STEPS),$(LONG)),\
	  { [ -e $(OUT)/$(ARM)_s$(sd)/wm/step_$$(printf %08d $(s))_pair_work.json ] || env $(G) $(PY) wm_measures.py score $(OUT)/$(ARM)_s$(sd) --step $(s) --decode pair $(PARTS) --chunk 16 >> $(OUT)/$(ARM)_s$(sd).wm.log 2>&1; } &&)) true

home:
	cd $(DEV) && $(foreach sd,$(SEEDS),$(foreach s,$(HOMES),\
	  { [ -e $(OUT)/$(ARM)_s$(sd)/wm/step_$$(printf %08d $(s))_pair_home64.json ] || env $(G) $(PY) wm_measures.py score $(OUT)/$(ARM)_s$(sd) --step $(s) --decode pair --set home --home-starts 64 --name home64 $(PARTS) --chunk 16 >> $(OUT)/$(ARM)_s$(sd).wm.log 2>&1; } &&)) true

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_watch.py tests/test_drift.py -q
