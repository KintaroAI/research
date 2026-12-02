# Makefile for experiment vm-00144-slow-transformer-plateau
#
# Task 00157 (the owner, 2026-12-01, to my proposal at the end of vm-00143: "yes to both and we need to understand if
# transformer keep learning or there is a plateu happening"). No new code. The one watching transformer
# (configs/W1_discs.json) in the disc world slowed 4 times (env.slow = 4), seed 1, 240k ticks:
#   OD4Mx   a window of 16 ticks (model.ctx = 16)                    the owner's word     the RTX 4090, alone
#   OD4x    the window of 8 ticks (vm-00141's OD4 run long)          mine                 the RTX 3090
# Every checkpoint (10k ticks apart) is scored on the exam, which reads the slowed world at every 4th world tick
# (wm_measures.Exam(fine=), Fine), so its numbers count in ticks of the world not slowed. GPUs: 0 = RTX 3090,
# 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID, under MPS. All scoring ran on the RTX 3090, one job at a time.
# Outputs go to ~/data/research/visual-motor-agent/exp_00144/.
#
# Usage:
#   make lives                                     — the two lives, each on its own card (OD4Mx about 3.5 hours)
#   make life ARM=OD4Mx CARD=1                     — one life on the card named
#   make score [ARMS=...] [STEPS="20000 ..."] [CARD=0]   — the exam at the life's ticks named (by default at every
#                                                    checkpoint), 16 dreamed ticks of the world not slowed; a score at
#                                                    hand is kept
#   make home [ARMS=...] [HOMES="60000 ..."] [CARD=0]    — each life's own world (64 starts) dreamed by the checkpoints
#                                                    named (after the life has ended)
#   make test                                      — tests/test_watch.py, tests/test_drift.py
#
# The README's tables, its pictures and its counts were made by scratch scripts in exp_00144/scratch (not in the
# repository). So were three scores that no target here makes: OD4x at 120k ticks on the other card with 16 windows a
# pass and vm-00141's OD4 at 60k ticks again (wm_measures.py score ... --out), and OD4Mx's 12 checkpoints of the second
# half on two exams of other discs (spare144.py 3001, spare144.py 3002: wm_measures.score with a ready exam of a spare
# seed; added after the independent reading). The four videos (exp_00144/videos; the owner: "generate videos") were made by
# video144.py there, with wm_video.py's drawing.

DEV = ../dev
PY = ./venv/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00144
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
CARD ?= 0
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) $(MPS)
SEED ?= 1
TICKS ?= 240000
ARMS ?= OD4Mx OD4x
MORE_OD4Mx = --set model.ctx=16
MORE_OD4x =
CHUNK_OD4Mx = 16
CHUNK_OD4x = 64
CARD_OD4Mx = 1
CARD_OD4x = 0
LONG = 10000 20000 30000 40000 50000 60000 70000 80000 90000 100000 110000 120000 130000 140000 150000 160000 170000 180000 \
  190000 200000 210000 220000 230000 240000
HOMES ?= 60000 120000 180000 240000
HORIZON ?= 16
PARTS = --parts regular course drift --horizon $(HORIZON)

.PHONY: lives life score home test

lives:
	$(MAKE) life ARM=OD4Mx CARD=$(CARD_OD4Mx) & $(MAKE) life ARM=OD4x CARD=$(CARD_OD4x) & wait

life:
	mkdir -p $(OUT)
	cd $(DEV) && { [ -e $(OUT)/$(ARM)_s$(SEED)/ckpt_final.bin ] || env $(G) $(PY) lifetime.py --config configs/W1_discs.json --seed $(SEED) --set name=$(ARM) --set env.slow=4 --set online.steps=$(TICKS) --set online.pred_score=1 $(MORE_$(ARM)) -o $(OUT)/$(ARM)_s$(SEED) > $(OUT)/$(ARM)_s$(SEED).log 2>&1; }

score:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(or $(STEPS),$(LONG)),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$$(printf %08d $(s))_pair_work.json ] || env $(G) $(PY) wm_measures.py score $(OUT)/$(a)_s$(SEED) --step $(s) --decode pair $(PARTS) --chunk $(CHUNK_$(a)) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true

home:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(HOMES),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$$(printf %08d $(s))_pair_home64.json ] || env $(G) $(PY) wm_measures.py score $(OUT)/$(a)_s$(SEED) --step $(s) --decode pair --set home --home-starts 64 --name home64 $(PARTS) --chunk $(CHUNK_$(a)) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_watch.py tests/test_drift.py -q
