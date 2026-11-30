# Makefile for experiment vm-00139-dreamed-ticks-universal
#
# Task 00152 (the owner's word of 2026-11-29: "lets do #2 yes - lets for same loos in the universal model"): vm-00138's
# loss on dreamed ticks brought to the universal model, the one watching transformer of vm-00120 (configs/W1_discs.json),
# in the form its dream allows: no gradient through the dream (self-forcing, task 00039), and now
#   - the windows that get dreamed steps are copies added to the update, so every window of the usual batch keeps its
#     real inputs: the dreamed steps are learned beside the real ones (online.sf_beside = 1; new),
#   - every replayed window gets one (online.sf_windows = 7),
#   - with real frames enough before the dreamed steps: a window of 16 ticks, the last 8 dreamed, always
#     (model.ctx = 16, online.sf_steps = 8, online.sf_fixed = 1; the last is new).
#   U8    window 16, a copy of each of the 7 replayed windows with its last 8 steps dreamed: the transfer
#   P16   window 16, no dreamed steps: its baseline
#   U3    window 8, a copy of each of the 7 replayed windows with its last 1 to 3 steps dreamed (mine: the cheap form)
# Seeds 1 and 2, one run each (in vm-00121 seed 1 was the only one of six seeds where dreamed steps gained on the exam).
# Beside them, from their weights: vm-00120's OD (no dreamed steps, window 8) and vm-00121's SD3 (2 of the 7 replayed
# windows get 1 to 3 dreamed steps in place of their real ones) of seeds 1 and 2, scored here again with today's parts.
# 60k ticks. GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID, under MPS. Outputs go to
# ~/data/research/visual-motor-agent/exp_00139/. Everything is scored on the RTX 4090 (CARD=1) with pair.
#
# Usage:
#   make runs CARD=1 ARMS="U8" SEEDS="1"   — the lives named, together on one card (alone on the RTX 4090: U8 about
#                                            7 hours, P16 about 50 minutes; U3 about 2 hours on the RTX 3090)
#   make score CARD=1                      — the exam (the regular part, the course, the drift part, its warm-ups, the
#                                            dream of 200 ticks) and each life's own world on 64 starts
#   make base CARD=1                       — the same for OD and SD3 of seeds 1 and 2, into exp_00139/<life>
#   make table                             — the drift part's tables, seed by seed (no GPU); SET=home64: the lives' own world
#   make ages CARD=1                       — the lives by their ticks: the exam's regular and drift parts at the
#                                            checkpoints of STEPS (OD and SD3 from their own checkpoints too)
#   make images                            — images/drift_s<seed>.png (a dreamed disc behind and to the side by dreamed
#                                            tick), images/history_s<seed>.png (the heading by the real ticks shown); no GPU
#                                            (images/strip_s<seed>.png is from exp_00139/scratch/long139.py, a scratch tool)
#   make test                              — tests/test_self_forcing.py (a card), tests/test_drift.py

DEV = ../dev
PY = ./venv/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00139
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
CARD ?= 1
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) $(MPS)
ARMS ?= U3 P16 U8
SEEDS ?= 1 2
SET_U3 = --set online.sf_windows=7 --set online.sf_steps=3 --set online.sf_beside=1
SET_P16 = --set model.ctx=16
SET_U8 = --set model.ctx=16 --set online.sf_windows=7 --set online.sf_steps=8 --set online.sf_beside=1 --set online.sf_fixed=1
BASES ?= OD SD3
RUN_OD = $(D)/exp_00120/OD
RUN_SD3 = $(D)/exp_00121/SD3
# windows a pass: 64 hold about 8 GB of a card with the window of 8; fewer beside the lives, and 16 with the window of
# 16. The number changes no result: OD of seed 1 scored with 32 gives vm-00137's drift part (scored with 64) to the digit
CHUNK_U3 = 32
CHUNK_P16 = 16
CHUNK_U8 = 16
CHUNK_OD = 32
CHUNK_SD3 = 32
WORK = --step 60000 --decode pair --parts regular course drift driftwarm free
OWN = --step 60000 --decode pair --set home --home-starts 64 --name home64 --parts regular course drift
STEPS ?= 20000 40000 50000
AGE = --decode pair --parts regular drift
SET ?= work
cols = "$(OUT)/OD_s$(1):none" "$(OUT)/SD3_s$(1):2 windows, in place" "$(OUT)/U3_s$(1)/wm:every window, beside" "$(OUT)/P16_s$(1)/wm:window 16" "$(OUT)/U8_s$(1)/wm:window 16, 8 dreamed"

.PHONY: runs score base ages table images test

runs:
	mkdir -p $(OUT)
	cd $(DEV) && ( $(foreach a,$(ARMS),$(foreach s,$(SEEDS),{ [ -e $(OUT)/$(a)_s$(s)/ckpt_final.bin ] || env $(G) $(PY) lifetime.py --config configs/W1_discs.json --seed $(s) --set name=$(a) $(SET_$(a)) -o $(OUT)/$(a)_s$(s) > $(OUT)/$(a)_s$(s).log 2>&1; } & )) wait )

score:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(SEEDS),env $(G) $(PY) wm_measures.py score $(OUT)/$(a)_s$(s) $(WORK) --chunk $(CHUNK_$(a)) >> $(OUT)/$(a)_s$(s).wm.log 2>&1 && \
	  env $(G) $(PY) wm_measures.py score $(OUT)/$(a)_s$(s) $(OWN) --chunk $(CHUNK_$(a)) >> $(OUT)/$(a)_s$(s).wm.log 2>&1 &&)) true

base:
	mkdir -p $(OUT)
	cd $(DEV) && $(foreach a,$(BASES),$(foreach s,$(SEEDS),env $(G) $(PY) wm_measures.py score $(RUN_$(a))_s$(s) $(WORK) --chunk $(CHUNK_$(a)) --out $(OUT)/$(a)_s$(s) >> $(OUT)/$(a)_s$(s).wm.log 2>&1 && \
	  env $(G) $(PY) wm_measures.py score $(RUN_$(a))_s$(s) $(OWN) --chunk $(CHUNK_$(a)) --out $(OUT)/$(a)_s$(s) >> $(OUT)/$(a)_s$(s).wm.log 2>&1 &&)) true

ages:
	cd $(DEV) && $(foreach t,$(STEPS),$(foreach s,$(SEEDS),\
	  $(foreach a,$(BASES),env $(G) $(PY) wm_measures.py score $(RUN_$(a))_s$(s) --step $(t) $(AGE) --chunk $(CHUNK_$(a)) --out $(OUT)/$(a)_s$(s) >> $(OUT)/$(a)_s$(s).wm.log 2>&1 &&) \
	  $(foreach a,$(ARMS),env $(G) $(PY) wm_measures.py score $(OUT)/$(a)_s$(s) --step $(t) $(AGE) --chunk $(CHUNK_$(a)) >> $(OUT)/$(a)_s$(s).wm.log 2>&1 &&))) true

table:
	cd $(DEV) && $(foreach s,$(SEEDS),$(PY) wm_measures.py drift $(call cols,$(s)) --set $(SET) &&) true

images:
	mkdir -p images
	cd $(DEV) && $(foreach s,$(SEEDS),$(PY) wm_measures.py drift $(call cols,$(s)) -o $(CURDIR)/images/drift_s$(s).png && \
	  $(PY) wm_measures.py drift $(call cols,$(s)) -o $(CURDIR)/images/history_s$(s).png --warm &&) true

test:
	cd $(DEV) && env $(G) OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_self_forcing.py tests/test_drift.py -q
