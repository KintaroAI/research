# Makefile for experiment vm-00134-frame-codes
#
# Task 00147 (the owner, 2026-11-28: "can we use CNN to create "description of one frame" - 4000 numbers. And then
# accumulate these frames and use it to train transformer? So transformer sees these numbers only and predicts next frame -
# so transformer works only with these abstract numbers"): a PyTorch model beside the universal one (dev/latent_wm.py).
# A CNN takes the frame to a code of 4 x 4 cells with 64 numbers each and a mirrored CNN paints it back (both learn from
# the painting error alone); a causal transformer over the codes of the last 32 frames predicts the next code and never
# sees a pixel; its dream goes on from its own codes. One watching life of 60,000 ticks, a step of learning a tick on the
# newest window and 7 from all the life so far.
#   AD1, AB1     the discs, the court: a frame's whole code is one token
#   AD16, AB16   the discs, the court: a token a cell of the grid
# Added when AD1 was read (mine: in the disc world one token of 192 numbers cannot take in a code of 1,024):
#   AD1s         the discs, one token a frame, a code of 4 x 4 cells with 12 numbers each (192 numbers: nothing is lost
#                where the code enters the predictor)
#   AD1w         the discs, one token a frame, the predictor twice as wide (d_model 384)
# Beside them, from their files: vm-00120's OD and OB of seed 1 (the one transformer on patches).
# The lives need a CUDA PyTorch: TORCH (~/venvs/vm-gpu/bin/python). The measures are wm_measures', through latent_wm.Latent.
# GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID.
# Outputs go to ~/data/research/visual-motor-agent/exp_00134/.
#
# Usage:
#   make runs CARD=1 ARMS="AD1 AB1"   — the lives named, together on one card
#   make score CARD=1                 — the exam (the working set) and the life's own world after its end
#   make base CARD=1                  — vm-00120's two lives on their own worlds (64 starts) and OB's long dreams, scored here
#   make table                        — the lives side by side (no GPU)
#   make images; make video           — images/ and the two videos

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00134
BASE = $(D)/exp_00120
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
G = CUDA_DEVICE_ORDER=PCI_BUS_ID $(MPS)
CARD ?= 1
TICKS ?= 60000
ARMS ?= AD1 AD16 AB1 AB16
CFG_AD1 = configs/W1_discs.json
CFG_AD16 = configs/W1_discs.json
CFG_AB1 = configs/W1_breakout.json
CFG_AB16 = configs/W1_breakout.json
CFG_AD1s = configs/W1_discs.json
CFG_AD1w = configs/W1_discs.json
TOK_AD1s = 1
TOK_AD1w = 1
MORE_AD1s = --code 12
MORE_AD1w = --d_model 384
BASE_AD1s = OD
BASE_AD1w = OD
TOK_AD1 = 1
TOK_AB1 = 1
TOK_AD16 = 16
TOK_AB16 = 16
BASE_AD1 = OD
BASE_AD16 = OD
BASE_AB1 = OB
BASE_AB16 = OB
RUNS = $(foreach a,$(ARMS),$(OUT)/$(a)_s1)

.PHONY: runs score base table images video

runs:
	mkdir -p $(OUT)
	cd $(DEV) && ( $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s1/ckpt_final.pt ] || env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) latent_wm.py life --config $(CFG_$(a)) --seed 1 --steps $(TICKS) --tokens $(TOK_$(a)) $(MORE_$(a)) -o $(OUT)/$(a)_s1 > $(OUT)/$(a)_s1.log 2>&1; } & ) wait )

FIRST = AD1 AD16 AB1 AB16
r = $(foreach a,$(1),$(OUT)/$(a)_s1)
T = env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) latent_wm.py
BEST = $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY)

# the measures of wm_measures.py through the adapter: the exam's working set for every life; the life's own world (64
# starts) for the first four; the long free dreams for AB16
score:
	cd $(DEV) && $(foreach a,$(FIRST) AD1s AD1w,$(T) score $(OUT)/$(a)_s1 --step $(TICKS) --set work &&) \
	  $(foreach a,$(FIRST),$(T) score $(OUT)/$(a)_s1 --step $(TICKS) --set home --home-starts 64 --name home64 &&) \
	  $(T) score $(OUT)/AB16_s1 --step $(TICKS) --set work --parts free

# vm-00120's two lives, scored into this experiment's folder with the same tool: their own worlds on 64 starts, and the
# court life's long free dreams (for the count of balls)
base:
	cd $(DEV) && env $(BEST) wm_measures.py score $(BASE)/OD_s1 --step 60000 --set home --home-starts 64 --name home64 --parts regular course --chunk 64 --out $(OUT)/OD_s1/wm && \
	  env $(BEST) wm_measures.py score $(BASE)/OB_s1 --step 60000 --set home --home-starts 64 --name home64 --parts regular course --chunk 64 --out $(OUT)/OB_s1/wm && \
	  env $(BEST) wm_measures.py score $(BASE)/OB_s1 --step 60000 --parts free --chunk 64 --out $(OUT)/OB_s1/wm

# the lives side by side (one seed each: wm_measures' compare pairs seeds and needs two)
table:
	cd $(DEV) && $(PY) latent_wm.py beside $(BASE)/OB_s1 $(call r,AB1 AB16) && $(PY) latent_wm.py beside $(BASE)/OD_s1 $(call r,AD1 AD16 AD1s AD1w) && \
	  $(PY) latent_wm.py beside $(call r,OB AB1 AB16) --set home64 && $(PY) latent_wm.py beside $(call r,OD AD1 AD16) --set home64

images:
	cd $(DEV) && $(PY) latent_wm.py figure $(BASE)/OB_s1 $(call r,AB1 AB16) --labels "the one transformer on patches (OB)" "frame codes, 1 token a frame (AB1)" "frame codes, 16 tokens (AB16)" -o $(CURDIR)/images/dreams_court.png && \
	  $(PY) latent_wm.py figure $(BASE)/OD_s1 $(call r,AD1 AD16) --labels "the one transformer on patches (OD)" "frame codes, 1 token a frame (AD1)" "frame codes, 16 tokens (AD16)" -o $(CURDIR)/images/dreams_discs.png && \
	  env $(BEST) latent_wm.py strip $(OUT)/AB16_s1 --beside $(BASE)/OB_s1 -o $(CURDIR)/images/strip_court.png && \
	  env $(BEST) latent_wm.py strip $(OUT)/AD16_s1 --beside $(BASE)/OD_s1 -o $(CURDIR)/images/strip_discs.png

# four stretches of the exam: the world, the dream on patches and the two dreams on codes (the project's Python: its
# PyTorch has no card, and the code model is small enough for the CPU)
video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && env $(BEST) wm_video.py "$(BASE)/OB_s1:the one transformer on patches" "$(OUT)/AB1_s1:frame codes, 1 token a frame" "$(OUT)/AB16_s1:frame codes, 16 tokens a frame" -o $(OUT)/videos/codes_court.mp4 --dream 64 --chunk 64 && \
	  env $(BEST) wm_video.py "$(BASE)/OD_s1:the one transformer on patches" "$(OUT)/AD1_s1:frame codes, 1 token a frame" "$(OUT)/AD16_s1:frame codes, 16 tokens a frame" -o $(OUT)/videos/codes_discs.mp4 --dream 32 --chunk 64
