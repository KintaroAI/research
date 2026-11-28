# Makefile for experiment vm-00129-few-real-pixels
#
# Task 00142 (the owner, 2026-11-28, to my proposal "let a little of the world in": "yes #2 is what I was thinking
# about - lets do it"): vm-00128's dreaming life with a few real pixels. online.mix below 1: every pixel of every
# frame the one watching transformer is given comes from its own prediction of that frame with probability mix, from
# the real frame otherwise. The court, one seed an arm, 60k.
#   R01B1, R05B1, R10B1   1, 5, 10 real pixels in a hundred; online.batch = 1 and online.mix_live = 1: the newest
#                         window only, as the model was given it while it lived
#   RALLB1                all but 1 pixel in 10,000 real (online.mix = .0001), the same update: a life that sees its
#                         frames, its picture made and scored the same way (the ceiling)
#   R01B, R05B, R10B      1, 5, 10 real pixels in a hundred with the usual update (the newest window and 7 replayed,
#                         each mixed again from its first frame)
# online.pred_score: at every tick the model's prediction of the frame, made from the frames before as it was given
# them, before the frame is mixed in and before the model learns from it.
# Beside them, from their files: vm-00128's lives with no real pixel (LB1, DB) and vm-00126's black lives (EB1, EB).
# GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID, under MPS.
# Outputs go to ~/data/research/visual-motor-agent/exp_00129/.
#
# Usage:
#   make runs CARD=0 ARMS="R01B1 R05B1"   — the lives named, together on one card
#   make after CARD=0                     — every life's last weights with learning off for 2,000 ticks more: going on
#                                           as it lived (its share of real pixels), and with the real pixels stopped
#   make table                            — the README's tables (no GPU)
#   make images                           — images/errors.png, sheet_fast.png, sheet_memory.png (no GPU)
#   make video                            — the world beside each life's picture (no GPU)
#   Options: MPS= (no MPS daemon), SEEDS (1), TICKS (60000)

DEV = ../dev
PY = ./venv/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00129
DREAM = $(D)/exp_00128
BLACK = $(D)/exp_00126
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
G = CUDA_DEVICE_ORDER=PCI_BUS_ID $(MPS)
CARD ?= 0
SEEDS ?= 1
TICKS ?= 60000
FAST = R01B1 R05B1 R10B1 RALLB1
MEMORY = R01B R05B R10B
ARMS ?= $(FAST) $(MEMORY)
MIX_R01B1 = 0.99
MIX_R05B1 = 0.95
MIX_R10B1 = 0.9
MIX_RALLB1 = 0.0001
MIX_R01B = 0.99
MIX_R05B = 0.95
MIX_R10B = 0.9
LIVED = --set online.batch=1 --set online.mix_live=1
MORE_R01B1 = $(LIVED)
MORE_R05B1 = $(LIVED)
MORE_R10B1 = $(LIVED)
MORE_RALLB1 = $(LIVED)
MORE_R01B =
MORE_R05B =
MORE_R10B =
KEEP = --set online.pred_score=1 --set online.pred_record=160 --set online.pred_every=20 --set online.mix_record=160
O = $(OUT)
RUNS = $(foreach a,$(ARMS),$(O)/$(a)_s1)
RUNS_FAST = $(DREAM)/LB1_s1 $(foreach a,$(FAST),$(O)/$(a)_s1)
RUNS_MEMORY = $(DREAM)/DB_s1 $(foreach a,$(MEMORY),$(O)/$(a)_s1)
BLACKS = $(BLACK)/EB1_s1 $(BLACK)/EB_s1

.PHONY: runs after table images video

# the lives named in ARMS, all at once on one card
runs:
	mkdir -p $(OUT)
	cd $(DEV) && for s in $(SEEDS); do \
	  $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s$$s/ckpt_final.bin ] || env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) lifetime.py --config configs/W1_breakout.json --seed $$s --set name=$(a) --set online.steps=$(TICKS) --set online.mix=$(MIX_$(a)) $(KEEP) $(MORE_$(a)) -o $(OUT)/$(a)_s$$s > $(OUT)/$(a)_s$$s.log 2>&1; } & ) \
	done; wait

# the last weights with learning off: the life going on as it lived, and with its real pixels stopped
after:
	cd $(DEV) && env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) pred_show.py dream_on $(RUNS) && \
	  env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) pred_show.py dream_on $(RUNS) --mix 1

# the picture's error over the life, the things in the kept pictures, how far the painted paddle is behind; then the last
# weights going on
table:
	cd $(DEV) && $(PY) pred_show.py table $(RUNS_FAST) $(RUNS_MEMORY) && \
	  $(PY) pred_show.py things $(RUNS_FAST) $(RUNS_MEMORY) $(BLACKS) && $(PY) pred_show.py trail $(RUNS_FAST) $(RUNS_MEMORY) $(BLACKS) && \
	  $(PY) pred_show.py things $(RUNS) --frames wm/dream_on_frames.npz && $(PY) pred_show.py things $(RUNS) --frames wm/dream_on_mix1_frames.npz

images:
	cd $(DEV) && $(PY) pred_show.py curves $(RUNS) -o $(CURDIR)/images/errors.png && \
	  $(PY) pred_show.py sheet $(RUNS_FAST) -o $(CURDIR)/images/sheet_fast.png && \
	  $(PY) pred_show.py sheet $(RUNS_MEMORY) -o $(CURDIR)/images/sheet_memory.png

# the world beside each life's picture: the life's first 160 ticks, every 100th tick, its last 160 ticks
video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && $(PY) pred_show.py video $(RUNS_FAST) --every 100 --head 160 --cols 5 -o $(OUT)/videos/pixels_fast.mp4 && \
	  $(PY) pred_show.py video $(RUNS_MEMORY) --every 100 --head 160 --cols 4 -o $(OUT)/videos/pixels_memory.mp4
