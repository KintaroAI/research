# Makefile for experiment vm-00130-fast-weights-blind
#
# Task 00143 (the owner, 2026-11-28, to my proposal "keep the model blind and widen the way in ... or the fast weights of
# vm-00094": "and then #1", "faster weights"): vm-00126's black lives and vm-00128's dreaming lives with the fast weights
# (online.fast = lambda, online.fast_k = k: W = S + F; F takes its own step from the newest window's gradient alone and
# decays; the fast step is given what the model is given). One seed an arm, 60k.
# The settings: long (lambda .99, k 1: vm-00094's, a half-life of 69 ticks), short (lambda .9, k 10: a half-life of 6.6
# ticks, ten times the step), strong (lambda .99, k 10), and for the dreaming life lambda .9 with k 30 and k 100.
#   FB1L, FB1S, FB1X   the court, a black frame, online.batch = 1 (the newest window only): long, short, strong
#   FBL, FBS, FBX      the court, a black frame, the usual update (the newest window and 7 replayed): long, short, strong
#   FL1S, FL1T, FL1H   the court, its own output (online.mix = 1, online.mix_live = 1), the newest window only: short, and
#                      the short decay with k 30 and k 100
#   FDS                the court, its own output, the usual update: short
#   FLD1S, FED1S       the disc world, the newest window only, short: its own output, a black frame
# All but the first six arms and FDS are mine, added as the first lives were seen (the task plan says when and why).
# A second seed of FL1S and FB1S: make runs ARMS="FL1S FB1S" SEEDS=2.
# online.pred_score: at every tick the model's picture of the frame before it learns from it.
# Beside them, from their files: the same lives without the fast weights, vm-00126's EB1, EB, ED1 and vm-00128's LB1, DB, LD1.
# GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID, under MPS.
# Outputs go to ~/data/research/visual-motor-agent/exp_00130/.
#
# Usage:
#   make runs CARD=0 ARMS="FB1L FB1S"   — the lives named, together on one card (SEEDS=2: the second seed)
#   make after CARD=0                   — the dreaming lives' dreams going on with the last weights and learning off
#   make table                          — the README's tables (no GPU)
#   make images                         — images/errors.png, sheet_newest.png, sheet_memory.png, sheet_discs.png (no GPU)
#   make video                          — the world beside each life's picture (no GPU)
#   Options: MPS= (no MPS daemon), SEEDS (1), TICKS (60000)

DEV = ../dev
PY = ./venv/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00130
DREAM = $(D)/exp_00128
BLACK = $(D)/exp_00126
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
G = CUDA_DEVICE_ORDER=PCI_BUS_ID $(MPS)
CARD ?= 0
SEEDS ?= 1
TICKS ?= 60000
ARMS ?= FB1L FB1S FB1X FL1S FL1T FL1H FBL FBS FBX FDS FED1S FLD1S
LONG = --set online.fast=0.99 --set online.fast_k=1
SHORT = --set online.fast=0.9 --set online.fast_k=10
STRONG = --set online.fast=0.99 --set online.fast_k=10
DARK = --set 'online.blind=[0,0,64,64]'
OWN = --set online.mix=1 --set online.mix_record=160
ONE = --set online.batch=1
LIVED = $(OWN) $(ONE) --set online.mix_live=1
MORE_FB1L = $(DARK) $(ONE) $(LONG)
MORE_FB1S = $(DARK) $(ONE) $(SHORT)
MORE_FB1X = $(DARK) $(ONE) $(STRONG)
MORE_FBL = $(DARK) $(LONG)
MORE_FBS = $(DARK) $(SHORT)
MORE_FBX = $(DARK) $(STRONG)
MORE_FL1S = $(LIVED) $(SHORT)
MORE_FL1T = $(LIVED) --set online.fast=0.9 --set online.fast_k=30
MORE_FL1H = $(LIVED) --set online.fast=0.9 --set online.fast_k=100
MORE_FDS = $(OWN) $(SHORT)
MORE_FLD1S = $(LIVED) $(SHORT)
MORE_FED1S = $(DARK) $(ONE) $(SHORT)
CFG = configs/W1_breakout.json
CFG_FLD1S = configs/W1_discs.json
CFG_FED1S = configs/W1_discs.json
KEEP = --set online.pred_score=1 --set online.pred_record=160 --set online.pred_every=20
O = $(OUT)
RUNS = $(foreach a,$(ARMS),$(O)/$(a)_s1)
ONES = $(BLACK)/EB1_s1 $(O)/FB1L_s1 $(O)/FB1S_s1 $(O)/FB1X_s1 $(DREAM)/LB1_s1 $(O)/FL1S_s1 $(O)/FL1T_s1 $(O)/FL1H_s1
EIGHTS = $(BLACK)/EB_s1 $(O)/FBL_s1 $(O)/FBS_s1 $(O)/FBX_s1 $(DREAM)/DB_s1 $(O)/FDS_s1
DISCS = $(BLACK)/ED1_s1 $(O)/FED1S_s1 $(DREAM)/LD1_s1 $(O)/FLD1S_s1
SECOND = $(O)/FB1S_s2 $(O)/FL1S_s2
DREAMS = $(O)/FL1S_s1 $(O)/FL1T_s1 $(O)/FL1H_s1 $(O)/FDS_s1 $(O)/FLD1S_s1 $(O)/FL1S_s2

.PHONY: runs after table images video

# the lives named in ARMS, all at once on one card
runs:
	mkdir -p $(OUT)
	cd $(DEV) && for s in $(SEEDS); do \
	  $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s$$s/ckpt_final.bin ] || env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) lifetime.py --config $(or $(CFG_$(a)),$(CFG)) --seed $$s --set name=$(a) --set online.steps=$(TICKS) $(KEEP) $(MORE_$(a)) -o $(OUT)/$(a)_s$$s > $(OUT)/$(a)_s$$s.log 2>&1; } & ) \
	done; wait

# the dreaming lives' dreams going on after the life's end with the last weights and learning off
after:
	cd $(DEV) && env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) pred_show.py dream_on $(DREAMS)

# the picture's error over the life, the things in the kept pictures, how far the painted paddle is behind
table:
	cd $(DEV) && $(PY) pred_show.py table $(RUNS) $(SECOND) && \
	  $(PY) pred_show.py things $(ONES) $(EIGHTS) $(SECOND) $(DISCS) && $(PY) pred_show.py trail $(ONES) $(EIGHTS) $(SECOND)

images:
	cd $(DEV) && $(PY) pred_show.py curves $(RUNS) -o $(CURDIR)/images/errors.png && \
	  $(PY) pred_show.py sheet $(ONES) -o $(CURDIR)/images/sheet_newest.png && \
	  $(PY) pred_show.py sheet $(EIGHTS) -o $(CURDIR)/images/sheet_memory.png && \
	  $(PY) pred_show.py sheet $(DISCS) -o $(CURDIR)/images/sheet_discs.png

# the world beside each life's picture: the life's first 160 ticks, every 100th tick, its last 160 ticks
video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && $(PY) pred_show.py video $(O)/FB1L_s1 $(O)/FB1S_s1 $(O)/FB1X_s1 $(O)/FL1S_s1 $(O)/FL1T_s1 $(O)/FL1H_s1 --every 100 --head 160 --cols 3 -o $(OUT)/videos/fast_court.mp4 && \
	  $(PY) pred_show.py video $(O)/FBL_s1 $(O)/FBS_s1 $(O)/FBX_s1 $(O)/FDS_s1 --every 100 --head 160 --cols 4 -o $(OUT)/videos/fast_memory.mp4 && \
	  $(PY) pred_show.py video $(O)/FED1S_s1 $(O)/FLD1S_s1 --every 100 --head 160 --cols 2 -o $(OUT)/videos/fast_discs.mp4
