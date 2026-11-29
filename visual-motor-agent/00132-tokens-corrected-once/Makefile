# Makefile for experiment vm-00132-tokens-corrected-once
#
# Task 00145 (the owner, 2026-11-28: "we probably want to correct every token only once so model will learn propagate
# correction back and learn how to predict on non-changing tokes"): vm-00131's dreaming life with input tokens that learn
# (online.tok), in which only the tokens of some places of the window take a step at an update (online.tok_at: 8 the
# newest tick, 7 the tick before it). With one place a tick's tokens are corrected once and then stay as they are.
# The disc world, seed 1. Every life is vm-00131's TD1d taken up again from its last weights (--init), as vm-00131's
# control TD1dC: 20,000 ticks, then 2,200 with the weights frozen (online.freeze_at), free dreams of 200 ticks every 50
# ticks in the last 2,200 ticks of the life and after the freeze (online.dreams, online.dreams_from).
#   H8a, H8b    place 8 (a tick's tokens corrected at its own tick): the tokens' step .03, .1
#   H7b         place 7 (a tick later, with the error of the frame they are read for): .1
#   H78b        places 7 and 8 (twice): .1
# Beside them, from vm-00131's files: TD1dC (all 8 places, .03) and TD1d.
# The second lives (mine, when the first were read: H7b follows the world best and its dream still leaves it in 4 ticks):
# H7b taken up again from its own last weights for 20,000 more ticks, with rests (online.tok_rest, vm-00131: stretches in
# which no token takes a step while the weights learn), now that the window is a history:
#   H7bC                 as it lived (the control: more life)
#   H7bZ1, H7bZ2, H7bZ3  rests [.05, 8], [.1, 8], [.05, 16]
#   (make runs ARMS="H7bC H7bZ1 H7bZ2 H7bZ3")
# A longer life (mine, when those were read: H7bC, 40,000 ticks corrected once, dreams better than H7b at 20,000):
#   H7bL                 H7bC taken up again from its last weights for 60,000 more ticks (make runs TICKS=60000 ARMS=H7bL)
#   H7bX                 H7bL taken up again for 200,000 more ticks (make runs TICKS=200000 ARMS=H7bX)
# GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID, under MPS.
# Outputs go to ~/data/research/visual-motor-agent/exp_00132/.
#
# Usage:
#   make frozen CARD=0; make looks     — the look before the lives: TD1d's last weights, no weight step, 2,200 ticks
#   make runs CARD=1                   — the lives, together on one card
#   make table                         — the README's tables (no GPU)
#   make images, make video            — the pictures and the videos (no GPU)
#   Options: MPS= (no MPS daemon), TICKS (20000: the life; 2,200 ticks follow with the weights frozen)

DEV = ../dev
PY = ./venv/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00132
FROM = $(D)/exp_00131/TD1d_s1/ckpt_final.bin
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
G = CUDA_DEVICE_ORDER=PCI_BUS_ID $(MPS)
CARD ?= 1
TICKS ?= 20000
AFTER = 2200
ARMS ?= H8a H8b H7b H78b
ETA_H8a = 0.03
ETA = 0.1
AT_H8a = [8]
AT_H8b = [8]
AT_H7b = [7]
AT_H78b = [7,8]
# H7b taken up again, with rests
AT_H7bC = [7]
AT_H7bZ1 = [7]
AT_H7bZ2 = [7]
AT_H7bZ3 = [7]
FROM_H7bC = $(OUT)/H7b_s1/ckpt_final.bin
FROM_H7bZ1 = $(FROM_H7bC)
FROM_H7bZ2 = $(FROM_H7bC)
FROM_H7bZ3 = $(FROM_H7bC)
AT_H7bL = [7]
FROM_H7bL = $(OUT)/H7bC_s1/ckpt_final.bin
AT_H7bX = [7]
FROM_H7bX = $(OUT)/H7bL_s1/ckpt_final.bin
MORE_H7bZ1 = --set 'online.tok_rest=[0.05,8]'
MORE_H7bZ2 = --set 'online.tok_rest=[0.1,8]'
MORE_H7bZ3 = --set 'online.tok_rest=[0.05,16]'
CFG = configs/W1_discs.json
DREAM = --set online.mix=1 --set online.mix_live=1 --set online.batch=1 --set online.mix_record=160
KEEP = --set online.pred_score=1 --set online.pred_record=160 --set online.pred_every=20
END = --set online.steps=$$(($(TICKS) + $(AFTER))) --set online.freeze_at=$(TICKS) --set 'online.dreams=[50,200]' --set online.dreams_from=$$(($(TICKS) - $(AFTER)))
RUNS = $(foreach a,$(ARMS),$(OUT)/$(a)_s1)
BESIDE = $(D)/exp_00131/TD1dC_s1

.PHONY: runs frozen looks table images video

runs:
	mkdir -p $(OUT)
	cd $(DEV) && ( $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s1/ckpt_final.bin ] || env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) lifetime.py --config $(CFG) --seed 1 --init $(or $(FROM_$(a)),$(FROM)) --set name=$(a) $(END) $(DREAM) --set online.tok=$(or $(ETA_$(a)),$(ETA)) --set 'online.tok_at=$(AT_$(a))' $(MORE_$(a)) $(KEEP) -o $(OUT)/$(a)_s1 > $(OUT)/$(a)_s1.log 2>&1; } & ) wait )

# the look before the lives: TD1d's last weights with no weight step (ppo.lr = 0), its disc world from the first tick for
# 2,200 ticks; read with the life's reader from tick 200 on
LOOK = P8a:0.03:[8] P8b:0.1:[8] P8c:0.3:[8] P8d:1.0:[8] P7a:0.03:[7] P7b:0.1:[7] P7c:0.3:[7] P78b:0.1:[7,8]
part = $(word $(2),$(subst :, ,$(1)))
frozen:
	mkdir -p $(OUT)/frozen
	cd $(DEV) && ( $(foreach r,$(LOOK),{ [ -e $(OUT)/frozen/$(call part,$(r),1)/ckpt_final.bin ] || env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) lifetime.py --config $(CFG) --seed 1 --init $(FROM) --set name=$(call part,$(r),1) --set ppo.lr=0 --set online.steps=$(AFTER) $(DREAM) --set online.tok=$(call part,$(r),2) --set 'online.tok_at=$(call part,$(r),3)' --set online.pred_score=1 --set online.pred_record=160 --set online.pred_every=2 --set online.save_every=100000 -o $(OUT)/frozen/$(call part,$(r),1) > $(OUT)/frozen/$(call part,$(r),1).log 2>&1; } & ) wait )

r = $(foreach a,$(1),$(OUT)/$(a)_s1)
FIRST = $(call r,H8a H8b H7b H78b)
SECOND = $(call r,H7bC H7bZ1 H7bZ2 H7bZ3)
LONG = $(call r,H7bL H7bX)

# the life (to the freeze), the ticks after the freeze, the true dreams; the picture by the ticks without correction
table:
	cd $(DEV) && $(PY) pred_show.py table $(BESIDE) $(FIRST) $(SECOND) $(LONG) && \
	  $(PY) pred_show.py things $(BESIDE) $(FIRST) $(SECOND) $(LONG) && \
	  $(PY) pred_show.py things $(BESIDE) $(FIRST) $(SECOND) $(LONG) --after && \
	  $(PY) pred_show.py dreams $(BESIDE) $(FIRST) $(SECOND) $(LONG) && \
	  $(PY) pred_show.py rests $(call r,H7bZ1 H7bZ2 H7bZ3)

# the look before the lives, read from tick 200 on
looks:
	cd $(DEV) && $(PY) pred_show.py looks $(OUT)/frozen

images:
	cd $(DEV) && $(PY) pred_show.py curves $(BESIDE) $(call r,H8b H7b H78b H7bL H7bX) -o $(CURDIR)/images/errors.png && \
	  $(PY) pred_show.py sheet $(BESIDE) $(FIRST) --ticks 1000 5000 10000 15000 19900 20000 -o $(CURDIR)/images/sheet.png && \
	  $(PY) pred_show.py dream_curves $(BESIDE) $(call r,H7b H7bC H7bL H7bX) -o $(CURDIR)/images/dream_reach.png \
	    --labels "every place, 8 times (vm-00131's TD1dC)" "once, 20k ticks (H7b)" "once, 40k (H7bC)" "once, 100k (H7bL)" "once, 300k (H7bX)" && \
	  $(PY) pred_show.py dream_sheet $(BESIDE) $(call r,H7b H7bC) --nth 20 --when life -o $(CURDIR)/images/dreams.png && \
	  $(PY) pred_show.py dream_sheet $(call r,H7bX) --nth 10 30 --when life -o $(CURDIR)/images/dreams_long.png

# the world beside each life's picture; true dreams beside the world as it went on
video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && $(PY) pred_show.py video $(BESIDE) $(call r,H8b H7b H78b) --every 100 --head 160 --cols 2 -o $(OUT)/videos/once.mp4 && \
	  $(PY) pred_show.py dream_video $(BESIDE) $(call r,H7b H7bC) --when life --pick 6 --length 60 --cols 3 -o $(OUT)/videos/once_dreams.mp4 && \
	  $(PY) pred_show.py dream_video $(call r,H7bX) --when life --pick 8 --length 60 --cols 1 -o $(OUT)/videos/long_dreams.mp4 && \
	  $(PY) pred_show.py dream_video $(call r,H7bX) --when life --pick 3 --cols 1 -o $(OUT)/videos/whole_dreams.mp4
