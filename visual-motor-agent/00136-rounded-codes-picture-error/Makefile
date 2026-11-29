# Makefile for experiment vm-00136-rounded-codes-picture-error
#
# Task 00149 (the owner, 2026-11-29: "yes please", to my proposal after vm-00135): the picture error back in the loss
# of a rounded frame code (dev/latent_wm.py --levels L --soft W). vm-00134's predictor learnt from two errors, its
# next code against the eye's and the frame painted from its next code against the real one; vm-00135's rounded codes
# from the first alone, since a pick of levels passes no gradient. Here the hand paints the expected next code (every
# number's levels weighed by their chances) and that picture's error goes to the predictor with the weight W beside
# the cross-entropy; --pick 1: the hand paints the picked code and the gradient is passed on as if from the expected
# one. W gives the picture error the share of the predictor's gradient it had in vm-00134 (measured: make weigh).
#   XD8    the discs, 8 levels, the expected code, W 80 (what was agreed)
#   XD2    the discs, 2 levels, the expected code, W 30 (mine)
#   XD8h   the discs, 8 levels, the picked code, W 80 (mine)
#   XB8    the court, 8 levels, the expected code, W 30 (mine: a guard)
# The same lives run again, with their own seed and settings (added after the reviews, mine: this model's own yardstick
# for what two runs of one life differ by):
#   YQD8, YXD8, YXD8h, YAD16   vm-00135's QD8, XD8, XD8h and vm-00134's AD16 once more
# Beside them, from their files: vm-00135's QD8, QD2, QB8 (rounded, no picture error) and QD0, vm-00134's AD16 and AB16,
# vm-00120's OD and OB of seed 1.
# The lives need a CUDA PyTorch: TORCH (~/venvs/vm-gpu/bin/python). GPUs: 0 = RTX 3090, 1 = RTX 4090 under
# CUDA_DEVICE_ORDER=PCI_BUS_ID. Outputs go to ~/data/research/visual-motor-agent/exp_00136/.
#
# Usage:
#   make weigh CARD=1                 — the errors' gradients on the predictor, measured on earlier lives (before the lives)
#   make runs CARD=1 ARMS="XD8 XD2"   — the lives named, together on one card (ARMS="YQD8 YXD8 YXD8h": the lives run again)
#   make score CARD=1                 — the exam, the long dreams, the life's own world
#   make own CARD=1                   — the picture error's share of the gradient on the lives' own batches (after the lives)
#   make othercard CARD=0             — the same weights scored on the other card, into exp_00136/othercard/
#   make devices                      — is a dream the same in another batch, on the other card, on the CPU (both cards)
#   make rescored CARD=1              — three first runs scored again on the same card (do they repeat their summaries?)
#   make samelife                     — a short life on the CPU under the code file as earlier lives had it and as it is now
#   make table                        — the lives side by side, their long dreams, their logs (no GPU)
#   make images; make video           — images/ and the video

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00136
ROUND = $(D)/exp_00135
CODES = $(D)/exp_00134
BASE = $(D)/exp_00120
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
G = CUDA_DEVICE_ORDER=PCI_BUS_ID $(MPS)
CARD ?= 1
TICKS ?= 60000
ARMS ?= XD8 XD2 XD8h XB8 YQD8 YXD8 YXD8h YAD16
CFG_XD8 = configs/W1_discs.json
CFG_XD2 = configs/W1_discs.json
CFG_XD8h = configs/W1_discs.json
CFG_XB8 = configs/W1_breakout.json
SET_XD8 = --levels 8 --soft 80
SET_XD2 = --levels 2 --soft 30
SET_XD8h = --levels 8 --soft 80 --pick 1
SET_XB8 = --levels 8 --soft 30
CFG_YQD8 = configs/W1_discs.json
CFG_YXD8 = configs/W1_discs.json
CFG_YXD8h = configs/W1_discs.json
CFG_YAD16 = configs/W1_discs.json
SET_YQD8 = --levels 8
SET_YXD8 = --levels 8 --soft 80
SET_YXD8h = --levels 8 --soft 80 --pick 1
SET_YAD16 =
r = $(foreach a,$(1),$(OUT)/$(a)_s1)
T = env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) latent_wm.py
# the project's Python has no card for the code model: its strips and the video run on the CPU, with few threads (with
# all 128 a dream of 200 ticks takes over ten minutes)
BEST = $(G) CUDA_VISIBLE_DEVICES=$(CARD) OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 $(PY)

.PHONY: weigh own othercard devices rescored samelife runs score table images video

weigh:
	mkdir -p $(OUT)/scratch
	cd $(DEV) && env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) $(OUT)/scratch/weigh136.py > $(OUT)/scratch/weigh136.jsonl

# after the lives (found by the review): the share on the lives' own batches; the same weights on the other card; a
# dream made again, alone, on the other card and on the CPU
own:
	cd $(DEV) && env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) $(OUT)/scratch/weigh136_own.py > $(OUT)/scratch/weigh136_own.jsonl

OTHER = $(ROUND)/QD8_s1 $(ROUND)/QD2_s1 $(OUT)/XD8_s1 $(OUT)/XD8h_s1 $(CODES)/AD16_s1 $(ROUND)/QB8_s1

othercard:
	cd $(DEV) && $(foreach x,$(OTHER),$(T) score $(x) --step $(TICKS) --set work --parts regular course free --out $(OUT)/othercard/$(notdir $(x))/wm &&) true

rescored:
	cd $(DEV) && $(foreach x,$(ROUND)/QD8_s1 $(OUT)/XD8_s1 $(CODES)/AD16_s1,$(T) score $(x) --step $(TICKS) --set work --parts regular course --out $(OUT)/again_scored/$(notdir $(x))/wm &&) true

samelife:
	cd $(DEV) && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 $(PY) $(OUT)/scratch/samelife136.py

devices:
	cd $(DEV) && env $(G) CUDA_VISIBLE_DEVICES=0,1 $(TORCH) $(OUT)/scratch/devices136.py > $(OUT)/scratch/devices136.jsonl

runs:
	mkdir -p $(OUT)
	cd $(DEV) && ( $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s1/ckpt_final.pt ] || $(T) life --config $(CFG_$(a)) --seed 1 --steps $(TICKS) --tokens 16 $(SET_$(a)) -o $(OUT)/$(a)_s1 > $(OUT)/$(a)_s1.log 2>&1; } & ) wait )

# wm_measures.py through the adapter, the dream with mode: the exam's working set (the regular part, the course, the
# long dreams) and the life's own world on 64 starts
score:
	cd $(DEV) && $(foreach a,$(ARMS),$(T) score $(OUT)/$(a)_s1 --step $(TICKS) --set work --parts regular course free && \
	  $(T) score $(OUT)/$(a)_s1 --step $(TICKS) --set home --home-starts 64 --name home64 &&) true

DISCS = $(BASE)/OD_s1 $(CODES)/AD16_s1 $(ROUND)/QD0_s1 $(ROUND)/QD8_s1 $(OUT)/XD8_s1 $(OUT)/XD8h_s1 $(ROUND)/QD2_s1 $(OUT)/XD2_s1
COURT = $(BASE)/OB_s1 $(CODES)/AB16_s1 $(ROUND)/QB8_s1 $(OUT)/XB8_s1

table:
	cd $(DEV) && $(PY) latent_wm.py beside $(DISCS) && $(PY) latent_wm.py beside $(COURT) && \
	  $(PY) latent_wm.py beside $(subst $(BASE)/OD_s1,$(CODES)/OD_s1,$(DISCS)) --set home64 && $(PY) latent_wm.py beside $(subst $(BASE)/OB_s1,$(CODES)/OB_s1,$(COURT)) --set home64 && \
	  $(PY) latent_wm.py long $(subst $(CODES)/AD16_s1,$(ROUND)/AD16_s1,$(DISCS)) && $(PY) latent_wm.py long $(subst $(BASE)/OB_s1,$(CODES)/OB_s1,$(COURT))
	cd $(DEV) && $(PY) latent_wm.py beside $(CODES)/AD16_s1 $(OUT)/YAD16_s1 $(ROUND)/QD8_s1 $(OUT)/YQD8_s1 $(OUT)/XD8_s1 $(OUT)/YXD8_s1 $(OUT)/XD8h_s1 $(OUT)/YXD8h_s1 && $(PY) latent_wm.py beside $(CODES)/AD16_s1 $(OUT)/YAD16_s1 $(ROUND)/QD8_s1 $(OUT)/YQD8_s1 $(OUT)/XD8_s1 $(OUT)/YXD8_s1 $(OUT)/XD8h_s1 $(OUT)/YXD8h_s1 --set home64
	tail -n 1 $(CODES)/AD16_s1.log $(ROUND)/QD8_s1.log $(ROUND)/QD2_s1.log $(ROUND)/QB8_s1.log $(foreach a,XD8 XD8h XD2 XB8,$(OUT)/$(a)_s1.log)

# the dreams by dreamed tick; a stretch of the exam, short and long: the world, and under it the dreams on codes, on
# codes of 8 levels, and on those with the picture error of the expected and of the picked code
STRIP_D = $(CODES)/AD16_s1:codes $(ROUND)/QD8_s1:"8 levels" $(OUT)/XD8_s1:"with the picture" $(OUT)/XD8h_s1:"picked" --copies 0

images:
	cd $(DEV) && $(PY) latent_wm.py figure $(CODES)/AD16_s1 $(ROUND)/QD8_s1 $(OUT)/XD8_s1 $(OUT)/XD8h_s1 --labels "codes (AD16)" "8 levels (QD8)" "8 levels, picture error (XD8)" "the same, picked code (XD8h)" -o $(CURDIR)/images/dreams_discs.png && \
	  $(PY) latent_wm.py figure $(CODES)/AB16_s1 $(ROUND)/QB8_s1 $(OUT)/XB8_s1 --labels "codes (AB16)" "8 levels (QB8)" "8 levels, picture error (XB8)" -o $(CURDIR)/images/dreams_court.png && \
	  env $(BEST) latent_wm.py strip $(STRIP_D) --ticks 1 2 4 8 16 32 -o $(CURDIR)/images/strip_discs.png && \
	  env $(BEST) latent_wm.py strip $(STRIP_D) --ticks 8 32 64 100 150 200 -o $(CURDIR)/images/long_discs.png

video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && env $(BEST) wm_video.py "$(CODES)/AD16_s1:codes" "$(ROUND)/QD8_s1:codes of 8 levels" "$(OUT)/XD8_s1:with the picture error" "$(OUT)/XD8h_s1:the same, picked code" -o $(OUT)/videos/picture_discs.mp4 --dream 32 --chunk 64
