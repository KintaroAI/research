# Makefile for experiment vm-00128-only-dreams
#
# Task 00141 (the owner, 2026-11-28: "I want a variation of black screen but we basically feed not black screen but
# output to input - so model still learn on real image but never sees it - it's only dreaming - the idea is to see if
# it can sync dream with real image over time"): the one watching transformer with online.mix = 1: every pixel of
# every frame it is given is its own dream of that frame, made from the frames before as it was given them; the real
# frame is only the target of its updates. One seed an arm, 60k.
#   DB, DD     the court, the discs: the usual update (the newest window and 7 replayed), every window dreamed again
#              from its first frame, as the mix is built
#   DB1, DD1   online.batch = 1: the newest window only, dreamed again from its first frame
#   LB1, LD1   online.batch = 1 and online.mix_live = 1 (new, mine): the newest window as the model was given it while
#              it lived, the last 8 frames of the life's own running dream
# online.pred_score: at every tick the model's picture of the frame before it learns from it; here the dreamed frame
# itself. Beside them, from their files: vm-00126's black lives EB, ED, EB1, ED1.
# GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID, under MPS.
# Outputs go to ~/data/research/visual-motor-agent/exp_00128/.
#
# Usage:
#   make runs CARD=0 ARMS="LB1 LD1"     — the lives named, together on one card
#   make after CARD=0                   — every life's dream going on with its last weights, learning off, for 2,000
#                                         ticks beside the life's own world (pred_show.py dream_on)
#   make table                          — the README's tables (no GPU): the picture's error, the things in the kept
#                                         pictures, how far the painted paddle is behind the real one
#   make images                         — images/errors.png, sheet_court.png, sheet_discs.png (no GPU)
#   make video                          — the world beside the dream, a world a video (no GPU)
#   Options: MPS= (no MPS daemon), SEEDS (1), TICKS (60000)

DEV = ../dev
PY = ./venv/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00128
BLACK = $(D)/exp_00126
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
G = CUDA_DEVICE_ORDER=PCI_BUS_ID $(MPS)
CARD ?= 0
SEEDS ?= 1
TICKS ?= 60000
ARMS ?= LB1 DB1 DB LD1 DD1 DD
COURT = LB1 DB1 DB
DISCS = LD1 DD1 DD
CFG_DB = configs/W1_breakout.json
CFG_DB1 = configs/W1_breakout.json
CFG_LB1 = configs/W1_breakout.json
CFG_DD = configs/W1_discs.json
CFG_DD1 = configs/W1_discs.json
CFG_LD1 = configs/W1_discs.json
MORE_DB =
MORE_DD =
MORE_DB1 = --set online.batch=1
MORE_DD1 = --set online.batch=1
MORE_LB1 = --set online.batch=1 --set online.mix_live=1
MORE_LD1 = --set online.batch=1 --set online.mix_live=1
DREAM = --set online.mix=1 --set online.pred_score=1 --set online.pred_record=160 --set online.pred_every=20 --set online.mix_record=160
O = $(OUT)
RUNS = $(foreach a,$(ARMS),$(O)/$(a)_s1)
BLACKS = $(BLACK)/EB1_s1 $(BLACK)/EB_s1 $(BLACK)/ED1_s1 $(BLACK)/ED_s1

.PHONY: runs after table images video

# the lives named in ARMS, all at once on one card
runs:
	mkdir -p $(OUT)
	cd $(DEV) && for s in $(SEEDS); do \
	  $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s$$s/ckpt_final.bin ] || env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) lifetime.py --config $(CFG_$(a)) --seed $$s --set name=$(a) --set online.steps=$(TICKS) $(DREAM) $(MORE_$(a)) -o $(OUT)/$(a)_s$$s > $(OUT)/$(a)_s$$s.log 2>&1; } & ) \
	done; wait

# the dream going on after the life's end with the last weights and learning off
after:
	cd $(DEV) && env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) pred_show.py dream_on $(RUNS)

# the picture's error over the life and the court's paddle (the dream lives, then the black ones), the reader on the kept
# pictures, and how far the painted paddle is behind the real one
table:
	cd $(DEV) && $(PY) pred_show.py table $(RUNS) && $(PY) pred_show.py table $(BLACKS) && \
	  $(PY) pred_show.py things $(RUNS) $(BLACKS) && $(PY) pred_show.py trail $(RUNS) $(BLACKS)

images:
	cd $(DEV) && $(PY) pred_show.py curves $(RUNS) -o $(CURDIR)/images/errors.png && \
	  $(PY) pred_show.py sheet $(foreach a,$(COURT),$(O)/$(a)_s1) $(BLACK)/EB1_s1 $(BLACK)/EB_s1 -o $(CURDIR)/images/sheet_court.png && \
	  $(PY) pred_show.py sheet $(foreach a,$(DISCS),$(O)/$(a)_s1) $(BLACK)/ED1_s1 $(BLACK)/ED_s1 -o $(CURDIR)/images/sheet_discs.png

# the world beside the dream: the life's first 160 ticks, every 100th tick, its last 160 ticks
video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && $(PY) pred_show.py video $(foreach a,$(COURT),$(O)/$(a)_s1) --every 100 --head 160 -o $(OUT)/videos/dream_court.mp4 && \
	  $(PY) pred_show.py video $(foreach a,$(DISCS),$(O)/$(a)_s1) --every 100 --head 160 -o $(OUT)/videos/dream_discs.mp4
