# Makefile for experiment vm-00138-loss-on-dreamed-ticks
#
# Task 00151 (step 3 of the owner's word of 2026-11-29: "yes please, that sounds good for #1 and #2 and queue #3 after
# it"): vm-00134's transformer on frame codes (the unrounded code, 16 tokens a frame) whose predictor also learns from
# dreamed ticks 2 to 8 of every window (dev/latent_wm.py --ahead 8): the dreamed code against the eye's code of the
# real frame and the frame painted from it against the real one, beside the usual loss on the next frame.
#   FD8, YFD8   the gradient passed back through the dream (what was agreed), two runs of seed 1
#   CD8, YCD8   the dreamed codes fed in again without their gradient (--ahead_cut 1; mine, the control), two runs
# Beside them, from their files: vm-00134's AD16 and its second run YAD16 (vm-00136), vm-00120's OD and vm-00121's SD3
# (patches, and patches with dreamed steps in training), scored for the drift part in vm-00137.
# The lives need a CUDA PyTorch: TORCH (~/venvs/vm-gpu/bin/python). GPUs: 0 = RTX 3090, 1 = RTX 4090 under
# CUDA_DEVICE_ORDER=PCI_BUS_ID. Outputs go to ~/data/research/visual-motor-agent/exp_00138/.
# Everything is scored on the RTX 4090 (CARD=1), as vm-00137's lives were.
#
# Usage:
#   make runs CARD=1 ARMS="FD8 CD8"   — the lives named, together on one card (about 2 hours for two)
#   make score CARD=1                 — the exam (the regular part, the course, the drift part, its warm-ups, the long
#                                       dreams), the life's own world on 64 starts, and what the code keeps
#   make table                        — the lives side by side, the drift part's tables, the logs' last rows (no GPU)
#   make images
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
SET_FD8 = --ahead 8
SET_YFD8 = --ahead 8
SET_CD8 = --ahead 8 --ahead_cut 1
SET_YCD8 = --ahead 8 --ahead_cut 1

# the tables' columns
RUNS = $(D)/exp_00134/AD16_s1 $(D)/exp_00136/YAD16_s1 $(foreach a,$(ARMS),$(OUT)/$(a)_s1)
DRIFT = "$(PROBE)/OD:patches" "$(PROBE)/SD3:patches, dreamed steps" "$(PROBE)/AD16:codes" "$(PROBE)/YAD16:codes, again" \
        "$(OUT)/FD8_s1/wm:dreamed ticks" "$(OUT)/YFD8_s1/wm:dreamed ticks, again" "$(OUT)/CD8_s1/wm:no gradient" "$(OUT)/YCD8_s1/wm:no gradient, again"
SHOWN = "patches" "patches, dreamed steps" "codes" "codes, again" "dreamed ticks" "dreamed ticks, again"
SET ?= work

.PHONY: runs score table images test

runs:
	mkdir -p $(OUT)
	cd $(DEV) && ( $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s1/ckpt_final.pt ] || $(T) life --config configs/W1_discs.json --seed 1 --steps $(TICKS) --tokens 16 $(SET_$(a)) -o $(OUT)/$(a)_s1 > $(OUT)/$(a)_s1.log 2>&1; } & ) wait )

score:
	cd $(DEV) && $(foreach a,$(ARMS),$(T) score $(OUT)/$(a)_s1 --step $(TICKS) --set work --parts regular course drift driftwarm free && \
	  $(T) score $(OUT)/$(a)_s1 --step $(TICKS) --set home --home-starts 64 --name home64 --parts regular course drift driftwarm && \
	  $(T) place $(OUT)/$(a)_s1 --step $(TICKS) &&) true

table:
	cd $(DEV) && $(PY) latent_wm.py beside $(RUNS) && $(PY) latent_wm.py beside $(RUNS) --set home64 && $(PY) latent_wm.py long $(D)/exp_00135/AD16_s1 $(foreach a,$(ARMS),$(OUT)/$(a)_s1)
	cd $(DEV) && $(PY) wm_measures.py drift $(DRIFT) --set $(SET) --pairs "codes" "codes, again" "dreamed ticks" "dreamed ticks, again" "no gradient" "no gradient, again"
	tail -n 1 $(D)/exp_00134/AD16_s1.log $(foreach a,$(ARMS),$(OUT)/$(a)_s1.log)

images:
	mkdir -p images
	cd $(DEV) && $(PY) wm_measures.py drift $(DRIFT) -o $(CURDIR)/images/drift.png --show $(SHOWN)
	cd $(DEV) && $(PY) wm_measures.py drift $(DRIFT) -o $(CURDIR)/images/history.png --warm --show $(SHOWN)

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_latent_wm.py tests/test_drift.py -q
