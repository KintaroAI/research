# Makefile for experiment vm-00135-discrete-frame-codes
#
# Task 00148 (the owner, 2026-11-29: "lets do descreete codes then"): vm-00134's transformer on frame codes
# (dev/latent_wm.py) with the code rounded. Every number of a frame's code (16 cells of 64 numbers) is rounded to one
# of L levels evenly spaced from -1 to 1, the gradient passing straight through the rounding; the hand paints from the
# rounded code, and eye and hand learn from the painting error alone. The predictor gives the chances of every number's
# levels in the next frame's code and learns by cross-entropy against the level the eye gives the next real frame. The
# dream: every number takes its most probable level (mode), or one drawn by its chances (dice: draw, draw0.7).
# One watching life of 60,000 ticks, 16 tokens a frame, everything else as vm-00134's AB16 and AD16.
#   QB8, QD8   the court, the discs: 8 levels
#   QB2, QD2   the court, the discs: 2 levels (every number a bit)
# A control, added when these were scored (mine): the rounded lives' predictor has no painted frame in its loss.
#   QB0, QD0   the court, the discs: the code not rounded (as vm-00134's AB16, AD16), the predictor's loss the code's alone (--pix 0)
# Beside them, from their files: vm-00134's AB16 and AD16 (the code not rounded), vm-00120's OB and OD of seed 1 (the
# one transformer on patches).
# The lives need a CUDA PyTorch: TORCH (~/venvs/vm-gpu/bin/python). The measures are wm_measures', through latent_wm.Latent.
# GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID.
# Outputs go to ~/data/research/visual-motor-agent/exp_00135/.
#
# Usage:
#   make runs CARD=1 ARMS="QB8 QD8 QB2"   — the lives named, together on one card (ARMS="QB0 QD0": the control)
#   make score CARD=1                     — the exam, the life's own world, the long dreams (mode; the court's with dice too)
#   make base CARD=1                      — vm-00134's AD16: its long dreams, scored into this experiment's folder
#   make table                            — the lives side by side, their long dreams, their logs (no GPU)
#   make images; make video               — images/ and the two videos

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00135
CODES = $(D)/exp_00134
BASE = $(D)/exp_00120
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
G = CUDA_DEVICE_ORDER=PCI_BUS_ID $(MPS)
CARD ?= 1
TICKS ?= 60000
ARMS ?= QB8 QD8 QB2 QD2 QB0 QD0
COURT = QB8 QB2
CFG_QB8 = configs/W1_breakout.json
CFG_QB2 = configs/W1_breakout.json
CFG_QD8 = configs/W1_discs.json
CFG_QD2 = configs/W1_discs.json
LEV_QB8 = 8
LEV_QD8 = 8
LEV_QB2 = 2
LEV_QD2 = 2
CFG_QB0 = configs/W1_breakout.json
CFG_QD0 = configs/W1_discs.json
LEV_QB0 = 0
LEV_QD0 = 0
MORE_QB0 = --pix 0
MORE_QD0 = --pix 0
r = $(foreach a,$(1),$(OUT)/$(a)_s1)
T = env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) latent_wm.py
BEST = $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY)

.PHONY: runs score base table images video

runs:
	mkdir -p $(OUT)
	cd $(DEV) && ( $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s1/ckpt_final.pt ] || $(T) life --config $(CFG_$(a)) --seed 1 --steps $(TICKS) --tokens 16 --levels $(LEV_$(a)) $(MORE_$(a)) -o $(OUT)/$(a)_s1 > $(OUT)/$(a)_s1.log 2>&1; } & ) wait )

# the measures of wm_measures.py through the adapter, the dream with mode: the exam's working set (the regular part, the
# course, the long dreams) and the life's own world on 64 starts; then the court lives' long dreams with dice (a
# decoding has a file of its own, so one life's scorings follow each other and never overlap)
score:
	cd $(DEV) && $(foreach a,$(ARMS),$(T) score $(OUT)/$(a)_s1 --step $(TICKS) --set work --parts regular course free && \
	  $(T) score $(OUT)/$(a)_s1 --step $(TICKS) --set home --home-starts 64 --name home64 &&) \
	  $(foreach a,$(filter $(COURT),$(ARMS)),$(foreach d,draw draw0.7,$(T) score $(OUT)/$(a)_s1 --step $(TICKS) --set work --parts free --decode $(d) &&)) true

# vm-00134's disc life on codes: its long dreams (not scored there), into this experiment's folder
base:
	cd $(DEV) && $(T) score $(CODES)/AD16_s1 --step 60000 --set work --parts free --out $(OUT)/AD16_s1/wm

# the lives side by side; their long dreams; the last rows of their logs
table:
	cd $(DEV) && $(PY) latent_wm.py beside $(BASE)/OB_s1 $(CODES)/AB16_s1 $(call r,QB0 QB8 QB2) && $(PY) latent_wm.py beside $(BASE)/OD_s1 $(CODES)/AD16_s1 $(call r,QD0 QD8 QD2) && \
	  $(PY) latent_wm.py beside $(CODES)/OB_s1 $(CODES)/AB16_s1 $(call r,QB0 QB8 QB2) --set home64 && $(PY) latent_wm.py beside $(CODES)/OD_s1 $(CODES)/AD16_s1 $(call r,QD0 QD8 QD2) --set home64 && \
	  $(PY) latent_wm.py long $(CODES)/OB_s1 $(CODES)/AB16_s1 $(OUT)/QB0_s1 $(foreach a,QB8 QB2,$(OUT)/$(a)_s1 $(OUT)/$(a)_s1@draw0.7 $(OUT)/$(a)_s1@draw) && \
	  $(PY) latent_wm.py long $(BASE)/OD_s1 $(OUT)/AD16_s1 $(call r,QD0 QD8 QD2)
	tail -n 1 $(CODES)/AB16_s1.log $(CODES)/AD16_s1.log $(foreach a,QB0 QB8 QB2 QD0 QD8 QD2,$(OUT)/$(a)_s1.log)

# a stretch of the exam: the world, and under it the dreams on patches, on codes and on codes of 8 and of 2 levels
STRIP_B = $(CODES)/AB16_s1:codes $(OUT)/QB8_s1:"8 levels" $(OUT)/QB2_s1:"2 levels" --beside $(BASE)/OB_s1 --copies 0
STRIP_D = $(CODES)/AD16_s1:codes $(OUT)/QD8_s1:"8 levels" $(OUT)/QD2_s1:"2 levels" --beside $(BASE)/OD_s1 --copies 0

images:
	cd $(DEV) && $(PY) latent_wm.py figure $(BASE)/OB_s1 $(CODES)/AB16_s1 $(call r,QB8 QB2) --labels "patches (OB)" "codes (AB16)" "codes of 8 levels (QB8)" "codes of 2 levels (QB2)" -o $(CURDIR)/images/dreams_court.png && \
	  $(PY) latent_wm.py figure $(BASE)/OD_s1 $(CODES)/AD16_s1 $(call r,QD8 QD2) --labels "patches (OD)" "codes (AD16)" "codes of 8 levels (QD8)" "codes of 2 levels (QD2)" -o $(CURDIR)/images/dreams_discs.png && \
	  env $(BEST) latent_wm.py strip $(STRIP_B) --ticks 1 2 4 8 16 32 -o $(CURDIR)/images/strip_court.png && \
	  env $(BEST) latent_wm.py strip $(STRIP_D) --ticks 1 2 4 8 16 32 -o $(CURDIR)/images/strip_discs.png && \
	  env $(BEST) latent_wm.py strip $(STRIP_B) --ticks 8 32 64 100 150 200 -o $(CURDIR)/images/long_court.png && \
	  env $(BEST) latent_wm.py strip $(STRIP_D) --ticks 8 32 64 100 150 200 -o $(CURDIR)/images/long_discs.png

# four stretches of the exam: the world, the dream on patches, on codes and on rounded codes (the project's Python: its
# PyTorch has no card, and the code model is small enough for the CPU)
video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && env $(BEST) wm_video.py "$(BASE)/OB_s1:patches" "$(CODES)/AB16_s1:codes" "$(OUT)/QB8_s1:codes of 8 levels" "$(OUT)/QB2_s1:codes of 2 levels" -o $(OUT)/videos/levels_court.mp4 --dream 64 --chunk 64 && \
	  env $(BEST) wm_video.py "$(BASE)/OD_s1:patches" "$(CODES)/AD16_s1:codes" "$(OUT)/QD8_s1:codes of 8 levels" "$(OUT)/QD2_s1:codes of 2 levels" -o $(OUT)/videos/levels_discs.mp4 --dream 32 --chunk 64
