# Makefile for experiment vm-00127-clock-input
#
# Task 00140 (the owner, 2026-11-28: "same as current experiment but it's not black - each pixel get random delta value
# ... each tick this value is added to input initially black image and once it reaches to 1 or more (the value) - it
# resets to zero ... and once you finish - do a replay and video"): the one watching transformer with online.clock:
# the frame it is given is a clock (every pixel a counter with its own constant step 0..255, back to 0 when it would be
# 256 or more) and has nothing of the world in it; the real frame is only the target of its updates, and a replayed
# step is given the clock of its own tick. One seed an arm, 60k.
#   CB, CD     the court, the discs: the usual update (the newest window and 7 replayed)
#   CB1, CD1   online.batch = 1: the newest window only (mine in vm-00126, kept so that the two stand side by side)
# online.pred_score: at every tick the model's picture of the frame before it learns from it (as vm-00126).
# The replay (pred_show.py replay): the last weights with learning off are given the clock of every tick of the life
# again, and of 2,000 ticks after its end, and paint each tick's frame. How a tick's window is handed over:
#   sliding   the tick with the 7 before it, as the life acts
#   chunk     the chunks of 8 ticks long-term memory holds, as the updates replayed them
#   alone     the tick by itself (mine, added after the first replays)
# and besides: chunk+mean (every pixel's expected value in place of the sharp picture; the lives with memory),
# sliding+meanbody, chunk+meanbody (the body's values held at their mean; the court lives).
# GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID, under MPS.
# Outputs go to ~/data/research/visual-motor-agent/exp_00127/.
#
# Usage:
#   make runs CARD=1 ARMS="CB CD"       — the lives named, together on one card
#   make replay CARD=1 ARMS="CB CD"     — the lives named replayed by their last weights, every way named above, at once
#   make table                          — the README's tables (no GPU)
#   make images                         — images/errors.png, held_<world>.png, replay_<world>.png (no GPU)
#   make film                           — the videos of the replays, a world a video (no GPU)
#   Options: MPS= (no MPS daemon), SEEDS (1), TICKS (60000)

DEV = ../dev
PY = ./venv/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00127
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
G = CUDA_DEVICE_ORDER=PCI_BUS_ID $(MPS)
CARD ?= 1
SEEDS ?= 1
TICKS ?= 60000
ARMS ?= CB CB1 CD CD1
HOW_CB = sliding chunk alone chunk+mean sliding+meanbody chunk+meanbody
HOW_CB1 = sliding chunk alone sliding+meanbody chunk+meanbody
HOW_CD = sliding chunk alone chunk+mean
HOW_CD1 = sliding chunk alone
O = $(OUT)
PANELS_court = $(O)/CB_s1@chunk $(O)/CB_s1@sliding $(O)/CB1_s1@chunk
PANELS_discs = $(O)/CD_s1@chunk $(O)/CD_s1@sliding $(O)/CD1_s1@chunk
CFG_CB = configs/W1_breakout.json
CFG_CB1 = configs/W1_breakout.json
CFG_CD = configs/W1_discs.json
CFG_CD1 = configs/W1_discs.json
MORE_CB =
MORE_CD =
MORE_CB1 = --set online.batch=1
MORE_CD1 = --set online.batch=1
CLOCK = --set online.clock=1 --set online.pred_score=1 --set online.pred_record=64 --set online.pred_every=100
SHOW = env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) pred_show.py

.PHONY: runs replay table images film

# the lives named in ARMS, all at once on one card
runs:
	mkdir -p $(OUT)
	cd $(DEV) && for s in $(SEEDS); do \
	  $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s$$s/ckpt_final.bin ] || env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) lifetime.py --config $(CFG_$(a)) --seed $$s --set name=$(a) --set online.steps=$(TICKS) $(CLOCK) $(MORE_$(a)) -o $(OUT)/$(a)_s$$s > $(OUT)/$(a)_s$$s.log 2>&1; } & ) \
	done; wait

# the lives named replayed by their last weights, each in a process of its own (the world is made once a life)
replay:
	cd $(DEV) && { $(foreach a,$(ARMS),$(SHOW) replay $(OUT)/$(a)_s1 --how $(HOW_$(a)) > $(OUT)/$(a)_s1.replay.log 2>&1 & ) wait; }

table:
	cd $(DEV) && $(PY) pred_show.py table $(foreach a,$(ARMS),$(OUT)/$(a)_s1) && \
	  $(PY) pred_show.py ways $(foreach a,$(ARMS),$(OUT)/$(a)_s1) && \
	  for w in chunk sliding alone; do for by in age step; do \
	    $(PY) pred_show.py replayed $(foreach a,$(ARMS),$(OUT)/$(a)_s1) --window $$w --by $$by || exit 1; done; done && \
	  $(PY) pred_show.py replayed $(OUT)/CB_s1 $(OUT)/CD_s1 --window chunk --decode mean && \
	  $(PY) pred_show.py replayed $(OUT)/CB_s1 $(OUT)/CB1_s1 --window chunk --body mean && \
	  $(PY) pred_show.py replayed $(OUT)/CB_s1 $(OUT)/CB1_s1 --body mean

images:
	cd $(DEV) && $(PY) pred_show.py curves $(foreach a,$(ARMS),$(OUT)/$(a)_s1) -o $(CURDIR)/images/errors.png && \
	  $(PY) pred_show.py held $(PANELS_court) -o $(CURDIR)/images/held_court.png && \
	  $(PY) pred_show.py held $(PANELS_discs) -o $(CURDIR)/images/held_discs.png && \
	  $(PY) pred_show.py filmstrip $(PANELS_court) -o $(CURDIR)/images/replay_court.png && \
	  $(PY) pred_show.py filmstrip $(PANELS_discs) -o $(CURDIR)/images/replay_discs.png

film:
	mkdir -p $(OUT)/videos
	cd $(DEV) && $(PY) pred_show.py film $(PANELS_court) -o $(OUT)/videos/replay_court.mp4 && \
	  $(PY) pred_show.py film $(PANELS_discs) -o $(OUT)/videos/replay_discs.mp4
