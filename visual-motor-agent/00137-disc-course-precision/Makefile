# Makefile for experiment vm-00137-disc-course-precision
#
# Task 00150 (the owner, 2026-11-29: "yes please, that sounds good for #1 and #2 and queue #3 after it", to my estimate
# that the precision of motion in the dream is where the effort should go first). No life is run: existing weights of
# the disc world, seed 1, the exam's working set.
#   1. a yardstick in pixels: wm_measures.py score --parts drift (a finer reader of a disc's place; how far behind and
#      to the side a dreamed disc is; its steady error in px a tick), beside the rulers that need no model;
#   2. a probe: where does the error enter? What the code keeps of a disc's place (latent_wm.py place), the first
#      dreamed tick from a real history, the dream's own drift, and the same after a short warm-up (--parts driftwarm).
# The lives (their weights at 60,000 ticks unless said):
#   OD, OD2      one transformer on patches (vm-00120's life and vm-00122's, the same seed run twice); OD200: vm-00122's at 200,000
#   SD3, SD32    patches with up to 3 dreamed steps in training (vm-00121's and vm-00122's); SD3200: vm-00122's at 200,000
#   AD16, YAD16  frame codes, 16 tokens a frame (vm-00134; run again in vm-00136)
#   QD0          codes without the painted frame in the predictor's loss (vm-00135)
#   QD8, YQD8    codes rounded to 8 levels (vm-00135; run again in vm-00136)
#   XD8, YXD8    rounded, the picture error of the expected code (vm-00136, both runs)
#   XD8h, YXD8h  rounded, the picture error of the picked code (vm-00136, both runs)
# Everything is scored on the RTX 4090 (CARD=1): a rounded code's dream differs with the card (vm-00136).
# GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID. Outputs go to
# ~/data/research/visual-motor-agent/exp_00137/<LIFE>/ (the summaries of the earlier experiments are not touched).
#
# Usage:
#   make score CARD=1     — the drift part and its warm-ups, every life, one after the other (about 15 minutes)
#   make score-home CARD=1 — the same parts on the lives' own world after their end (64 starts)
#   make place CARD=1     — what the code keeps (the code lives)
#   make table            — the tables of the README (no GPU); SET=home64: the lives' own world; table-all, table-twice
#   make images           — images/
#   make test             — the tests of the reader and the part (no GPU)

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00137
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
CARD ?= 1
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) $(MPS) OMP_NUM_THREADS=16
PARTS ?= drift driftwarm
OWN = --set home --home-starts 64 --name home64
SET ?= work

# a life: its run and the tick of its weights
TOKEN = OD OD2 OD200 SD3 SD32 SD3200
CODES = AD16 YAD16 QD0 QD8 YQD8 XD8 YXD8 XD8h YXD8h
RUN_OD = $(D)/exp_00120/OD_s1
RUN_OD2 = $(D)/exp_00122/OD_s1
RUN_OD200 = $(D)/exp_00122/OD_s1
RUN_SD3 = $(D)/exp_00121/SD3_s1
RUN_SD32 = $(D)/exp_00122/SD3_s1
RUN_SD3200 = $(D)/exp_00122/SD3_s1
RUN_AD16 = $(D)/exp_00134/AD16_s1
RUN_YAD16 = $(D)/exp_00136/YAD16_s1
RUN_QD0 = $(D)/exp_00135/QD0_s1
RUN_QD8 = $(D)/exp_00135/QD8_s1
RUN_YQD8 = $(D)/exp_00136/YQD8_s1
RUN_XD8 = $(D)/exp_00136/XD8_s1
RUN_YXD8 = $(D)/exp_00136/YXD8_s1
RUN_XD8h = $(D)/exp_00136/XD8h_s1
RUN_YXD8h = $(D)/exp_00136/YXD8h_s1
STEP_OD200 = 200000
STEP_SD3200 = 200000
step = $(or $(STEP_$(1)),60000)

# the tables' columns: FOLDER[@STEP]:LABEL
MAIN = "$(OUT)/OD:patches" "$(OUT)/OD200@200000:patches, 200k" "$(OUT)/SD3:patches, dreamed steps" "$(OUT)/AD16:codes" \
       "$(OUT)/QD0:codes, no picture error" "$(OUT)/QD8:rounded" "$(OUT)/XD8:rounded, picture error" "$(OUT)/XD8h:rounded, picked"
SHOWN = "patches" "patches, 200k" "patches, dreamed steps" "codes" "rounded" "rounded, picked"
ALL = $(OUT)/OD:OD $(OUT)/OD2:OD2 $(OUT)/OD200@200000:OD200 $(OUT)/SD3:SD3 $(OUT)/SD32:SD32 $(OUT)/SD3200@200000:SD3200 $(OUT)/AD16:AD16 $(OUT)/YAD16:YAD16 \
      $(OUT)/QD0:QD0 $(OUT)/QD8:QD8 $(OUT)/YQD8:YQD8 $(OUT)/XD8:XD8 $(OUT)/YXD8:YXD8 $(OUT)/XD8h:XD8h $(OUT)/YXD8h:YXD8h
TWICE = $(OUT)/OD:OD $(OUT)/OD2:OD2 $(OUT)/SD3:SD3 $(OUT)/SD32:SD32 $(OUT)/AD16:AD16 $(OUT)/YAD16:YAD16 $(OUT)/QD8:QD8 $(OUT)/YQD8:YQD8 \
        $(OUT)/XD8:XD8 $(OUT)/YXD8:YXD8 $(OUT)/XD8h:XD8h $(OUT)/YXD8h:YXD8h
PAIRS = OD OD2 SD3 SD32 AD16 YAD16 QD8 YQD8 XD8 YXD8 XD8h YXD8h

.PHONY: score score-token score-codes score-home place table table-all table-twice images test

score: score-codes score-token

score-codes:
	cd $(DEV) && $(foreach a,$(CODES),$(G) $(TORCH) latent_wm.py score $(RUN_$(a)) --step $(call step,$(a)) --parts $(PARTS) --out $(OUT)/$(a) &&) true

score-token:
	cd $(DEV) && $(foreach a,$(TOKEN),$(G) $(PY) wm_measures.py score $(RUN_$(a)) --step $(call step,$(a)) --parts $(PARTS) --chunk 64 --out $(OUT)/$(a) &&) true

# the lives' own world after their end, 64 starts (added after the first look: on the exam the food discs of the sizes
# the life knows keep their pace and the smaller ones do not, so the exam mixes the dream with the meeting of new discs)
score-home:
	cd $(DEV) && $(foreach a,$(CODES),$(G) $(TORCH) latent_wm.py score $(RUN_$(a)) --step $(call step,$(a)) --parts $(PARTS) $(OWN) --out $(OUT)/$(a) &&) true
	cd $(DEV) && $(foreach a,$(TOKEN),$(G) $(PY) wm_measures.py score $(RUN_$(a)) --step $(call step,$(a)) --parts $(PARTS) --chunk 64 $(OWN) --out $(OUT)/$(a) &&) true

place:
	cd $(DEV) && $(foreach a,$(CODES),$(G) $(TORCH) latent_wm.py place $(RUN_$(a)) --step $(call step,$(a)) --out $(OUT)/$(a) &&) true

table:
	cd $(DEV) && $(PY) wm_measures.py drift $(MAIN) --set $(SET)

table-all:
	cd $(DEV) && $(PY) wm_measures.py drift $(ALL) --set $(SET)

table-twice:
	cd $(DEV) && $(PY) wm_measures.py drift $(TWICE) --pairs $(PAIRS) --set $(SET)

images:
	mkdir -p images
	cd $(DEV) && $(PY) wm_measures.py drift $(MAIN) -o $(CURDIR)/images/drift.png --show $(SHOWN)
	cd $(DEV) && $(PY) wm_measures.py drift $(MAIN) -o $(CURDIR)/images/history.png --warm --show $(SHOWN)

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_drift.py tests/test_latent_wm.py -q
