# Makefile for experiment vm-00147-movement-tokens
#
# Task 00160 (the owner, 2026-12-08: "there can be multiple bottlenecks ... another set is movement"; "yes lets do
# this"). vm-00135's transformer on rounded frame codes (dev/latent_wm.py --tokens 16 --levels 8) in the disc world
# slowed 4 times (--set env.slow=4), with and without a second bottleneck: a movement eye that is given the frame 4
# ticks before and the frame itself and gives 8 numbers a cell (--move 8 --move_gap 4); the predictor is the same
# transformer on tokens that hold both kinds. 240k ticks, a checkpoint every 10k ticks.
#   Q4, YQ4   the rounded code alone (the baseline), two runs of seed 1; Q4 also on seed 2
#   M4, YM4   with the movement code, two runs of seed 1; M4 also on seed 2
# Every checkpoint is scored on the exam, which reads the slowed world at every 4th world tick (wm_measures.Exam(fine=),
# Fine), so its numbers count in ticks of the world not slowed. All scores on one card (a rounded code's dream differs
# with the card, vm-00136). The lives need a CUDA PyTorch: TORCH (~/venvs/vm-gpu/bin/python). GPUs: 0 = RTX 3090,
# 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID. Outputs go to ~/data/research/visual-motor-agent/exp_00147/.
#
# The scores: one job at a time on a card (two at once beside three lives ran out of the card's memory); while the lives
# ran, a scratch script (exp_00147/scratch/follow147.sh 1) called `make score` for each checkpoint as it appeared.
#
# The README's readings, tables, pictures and counts were made by scratch scripts in exp_00147/scratch (not in the
# repository; the README's Reproduction names each): read147.py (the plan's reading), gen147.py (the tables),
# cells147.py (the movement code by the cell, at every checkpoint), ablate147.py (the movement lives' checkpoints
# examined with the movement numbers changed at the exam only), fig147.py (images/), video147.py, check147.py (the
# README's numbers counted again); after the report's independent reading: dice147.sh (what `make dice` does, as it
# ran), ticks147.py (the dream at every tick of the model), still147.py (the movement eye given a frame twice).
#
# Usage:
#   make pilot [CARD=1]                              — the short look before the lives: M4 for 20k ticks (exp_00147/pilot)
#   make life ARM=M4 SEED=1 CARD=1                   — one life on the card named
#   make lives                                       — the six lives, three a card
#   make movement                                    — the three with a movement code alone (they were started again
#                                                      after the first three were stopped: the README, Method)
#   make score [ARMS="Q4 M4"] [SEED=1] [STEPS="10000 ..."] [CARD=1]  — the exam at the life's ticks named (by default
#                                                      every 10k ticks), 16 dreamed ticks of the world not slowed; a
#                                                      score at hand is kept
#   make dice [ARMS="Q4 M4"] [SEED=1] [STEPS="..."] [CARD=1] [DICE=2]  — the same checkpoints dreamed with dice in
#                                                      place of each number's most probable level (score --decode draw
#                                                      --dice N), into exp_00147/dice/throw<N>/; a score at hand is kept
#                                                      (the report's independent reader made throw 0, kept in
#                                                      exp_00147/review/gpu/draw; mine is throw 2)
#   make test                                        — tests/test_latent_wm.py, tests/test_drift.py (no GPU)

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00147
CARD ?= 1
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD)
T = $(G) OMP_NUM_THREADS=16 $(TORCH) latent_wm.py
ARM ?= M4
ARMS ?= Q4 YQ4 M4 YM4
SEED ?= 1
TICKS ?= 240000
BASE = --tokens 16 --levels 8 --set env.slow=4
SET_Q4 =
SET_YQ4 =
SET_M4 = --move 8 --move_gap 4
SET_YM4 = --move 8 --move_gap 4
LONG = $(shell seq 10000 10000 $(TICKS))
HORIZON ?= 16
PARTS = --parts regular course drift --horizon $(HORIZON)

DICE ?= 2
THROW = $(OUT)/dice/throw$(DICE)

.PHONY: pilot lives movement life score dice test

pilot:
	mkdir -p $(OUT)/pilot
	cd $(DEV) && env $(T) life --config configs/W1_discs.json --seed 1 --steps 20000 $(BASE) $(SET_M4) -o $(OUT)/pilot/M4_s1 > $(OUT)/pilot/M4_s1.log 2>&1

lives:
	$(MAKE) life ARM=Q4 SEED=1 CARD=1 & $(MAKE) life ARM=YQ4 SEED=1 CARD=0 & $(MAKE) life ARM=Q4 SEED=2 CARD=0 & $(MAKE) movement & wait

# the three lives with a movement code (seed 2's on the card of seed 2's baseline)
movement:
	$(MAKE) life ARM=M4 SEED=1 CARD=1 & $(MAKE) life ARM=YM4 SEED=1 CARD=1 & $(MAKE) life ARM=M4 SEED=2 CARD=0 & wait

life:
	mkdir -p $(OUT)
	cd $(DEV) && { [ -e $(OUT)/$(ARM)_s$(SEED)/ckpt_final.pt ] || env $(T) life --config configs/W1_discs.json --seed $(SEED) --steps $(TICKS) $(BASE) $(SET_$(ARM)) -o $(OUT)/$(ARM)_s$(SEED) > $(OUT)/$(ARM)_s$(SEED).log 2>&1; }

score:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(or $(STEPS),$(LONG)),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$$(printf %08d $(s))_pair_work.json ] || env $(T) score $(OUT)/$(a)_s$(SEED) --step $(s) $(PARTS) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true

dice:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(or $(STEPS),$(LONG)),\
	  { [ -e $(THROW)/$(a)_s$(SEED)/step_$$(printf %08d $(s))_draw_work.json ] || { mkdir -p $(THROW)/$(a)_s$(SEED) && env $(T) score $(OUT)/$(a)_s$(SEED) --step $(s) --decode draw --dice $(DICE) $(PARTS) --out $(THROW)/$(a)_s$(SEED) >> $(THROW)/log_card$(CARD).txt 2>&1; }; } &&)) true

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_latent_wm.py tests/test_drift.py -q
