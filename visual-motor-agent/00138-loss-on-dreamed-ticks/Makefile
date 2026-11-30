# Makefile for experiment vm-00138-loss-on-dreamed-ticks
#
# Task 00151 (step 3 of the owner's word of 2026-11-29: "yes please, that sounds good for #1 and #2 and queue #3 after
# it"): vm-00134's transformer on frame codes (the unrounded code, 16 tokens a frame) whose predictor also learns from
# dreamed ticks 2 to 8 of every window (dev/latent_wm.py --ahead 8): the dreamed code against the eye's code of the
# real frame and the frame painted from it against the real one, beside the usual loss on the next frame.
#   FD8, YFD8   the gradient passed back through the dream (what was agreed), two runs of seed 1
#   CD8, YCD8   the dreamed codes fed in again without their gradient (--ahead_cut 1; mine, the control), two runs
#   SEED=2      a second seed (mine, added after an independent review of the report: in vm-00121 seed 1 was the only
#               one of six seeds where training on dreamed steps gained on the exam): AD16 (vm-00134's life, no such
#               loss), FD8 and CD8, one run each
# Beside them, from their files: vm-00134's AD16 and its second run YAD16 (vm-00136), vm-00120's OD and vm-00121's SD3
# (patches, and patches with dreamed steps in training), scored for the drift part in vm-00137.
# The lives need a CUDA PyTorch: TORCH (~/venvs/vm-gpu/bin/python). GPUs: 0 = RTX 3090, 1 = RTX 4090 under
# CUDA_DEVICE_ORDER=PCI_BUS_ID. Outputs go to ~/data/research/visual-motor-agent/exp_00138/.
# Everything is scored on the RTX 4090 (CARD=1), as vm-00137's lives were.
#
# Usage:
#   make runs CARD=1 ARMS="FD8 CD8"   — the lives named, together on one card (about 90 minutes for two); SEED=2: the
#                                       second seed (ARMS="AD16 FD8 CD8")
#   make score CARD=1                 — the exam (the regular part, the course, the drift part, its warm-ups, the long
#                                       dreams), the life's own world on 64 starts, and what the code keeps
#   make table                        — the lives side by side, the drift part's tables, the logs' last rows (no GPU)
#   make table2                       — the same for the second seed's three lives
#   make images                       — images/ (the drift by dreamed tick, the heading by the history shown, strips)
#                                       (images/long200.png and long200_s2.png are from exp_00138/scratch/long138.py)
#   make video                        — exp_00138/videos/ahead_discs.mp4 (32 dreamed ticks), ahead_long.mp4 (200)
#   make test                         — tests/test_latent_wm.py, tests/test_drift.py (no GPU)

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00138
PROBE = $(D)/exp_00137
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
CARD ?= 1
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) $(MPS)
T = $(G) OMP_NUM_THREADS=16 $(TORCH) latent_wm.py
TICKS ?= 60000
ARMS ?= FD8 YFD8 CD8 YCD8
SEED ?= 1
SET_AD16 =
SET_FD8 = --ahead 8
SET_YFD8 = --ahead 8
SET_CD8 = --ahead 8 --ahead_cut 1
SET_YCD8 = --ahead 8 --ahead_cut 1

# the tables' columns
RUNS = $(D)/exp_00134/AD16_s1 $(D)/exp_00136/YAD16_s1 $(foreach a,$(ARMS),$(OUT)/$(a)_s1)
DRIFT = "$(PROBE)/OD:patches" "$(PROBE)/SD3:patches, dreamed steps" "$(PROBE)/AD16:codes" "$(PROBE)/YAD16:codes, again" \
        "$(OUT)/FD8_s1/wm:dreamed ticks" "$(OUT)/YFD8_s1/wm:dreamed ticks, again" "$(OUT)/CD8_s1/wm:no gradient" "$(OUT)/YCD8_s1/wm:no gradient, again"
SHOWN = "codes" "codes, again" "dreamed ticks" "dreamed ticks, again" "no gradient" "no gradient, again"
SET ?= work

# the strips and the video: the project's Python has no card for the code model, so they run on the CPU with few
# threads (vm-00136). A stretch of the exam, short and long: the world, and under it the dreams of vm-00134's codes, of
# the two runs with the loss on dreamed ticks and of the two without the gradient
BEST = $(G) OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 $(PY)
STRIP = $(D)/exp_00134/AD16_s1:codes $(OUT)/FD8_s1:"dreamed ticks" $(OUT)/YFD8_s1:"again" $(OUT)/CD8_s1:"no gradient" $(OUT)/YCD8_s1:"again" --copies 0

.PHONY: runs score table table2 images video test

runs:
	mkdir -p $(OUT)
	cd $(DEV) && ( $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s$(SEED)/ckpt_final.pt ] || $(T) life --config configs/W1_discs.json --seed $(SEED) --steps $(TICKS) --tokens 16 $(SET_$(a)) -o $(OUT)/$(a)_s$(SEED) > $(OUT)/$(a)_s$(SEED).log 2>&1; } & ) wait )

score:
	cd $(DEV) && $(foreach a,$(ARMS),$(T) score $(OUT)/$(a)_s$(SEED) --step $(TICKS) --set work --parts regular course drift driftwarm free && \
	  $(T) score $(OUT)/$(a)_s$(SEED) --step $(TICKS) --set home --home-starts 64 --name home64 --parts regular course drift driftwarm && \
	  $(T) place $(OUT)/$(a)_s$(SEED) --step $(TICKS) &&) true

table:
	cd $(DEV) && $(PY) latent_wm.py beside $(RUNS) && $(PY) latent_wm.py beside $(RUNS) --set home64 && $(PY) latent_wm.py long $(D)/exp_00135/AD16_s1 $(foreach a,$(ARMS),$(OUT)/$(a)_s1)
	cd $(DEV) && $(PY) wm_measures.py drift $(DRIFT) --set $(SET) --pairs "codes" "codes, again" "dreamed ticks" "dreamed ticks, again" "no gradient" "no gradient, again"
	tail -n 1 $(D)/exp_00134/AD16_s1.log $(foreach a,$(ARMS),$(OUT)/$(a)_s1.log)

# the second seed: its plain life, the loss on dreamed ticks and the control
SEED2 = $(OUT)/AD16_s2 $(OUT)/FD8_s2 $(OUT)/CD8_s2
table2:
	cd $(DEV) && $(PY) latent_wm.py beside $(SEED2) && $(PY) latent_wm.py beside $(SEED2) --set home64 && $(PY) latent_wm.py long $(SEED2)
	cd $(DEV) && $(PY) wm_measures.py drift "$(OUT)/AD16_s2/wm:codes, seed 2" "$(OUT)/FD8_s2/wm:dreamed ticks, seed 2" "$(OUT)/CD8_s2/wm:no gradient, seed 2" --set $(SET)

images:
	mkdir -p images
	cd $(DEV) && $(PY) wm_measures.py drift $(DRIFT) -o $(CURDIR)/images/drift.png --show $(SHOWN)
	cd $(DEV) && $(PY) wm_measures.py drift $(DRIFT) -o $(CURDIR)/images/history.png --warm --show $(SHOWN)
	cd $(DEV) && env $(BEST) latent_wm.py strip $(STRIP) --ticks 1 2 4 8 16 32 -o $(CURDIR)/images/strip_discs.png && \
	  env $(BEST) latent_wm.py strip $(STRIP) --ticks 8 32 64 100 150 200 -o $(CURDIR)/images/long_discs.png

video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && env $(BEST) wm_video.py "$(D)/exp_00134/AD16_s1:codes" "$(OUT)/FD8_s1:with the loss on dreamed ticks" "$(OUT)/CD8_s1:the same, no gradient" -o $(OUT)/videos/ahead_discs.mp4 --dream 32 --chunk 64
	cd $(DEV) && env $(BEST) wm_video.py "$(D)/exp_00134/AD16_s1:codes" "$(OUT)/FD8_s1:with the loss on dreamed ticks" "$(OUT)/YFD8_s1:the same, again" "$(OUT)/CD8_s1:no gradient" "$(OUT)/YCD8_s1:no gradient, again" -o $(OUT)/videos/ahead_long.mp4 --real 20 --warm 64 --dream 200 --outline 16 --starts 3 --chunk 64

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_latent_wm.py tests/test_drift.py -q
