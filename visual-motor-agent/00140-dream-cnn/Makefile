# Makefile for experiment vm-00140-dream-cnn
#
# Task 00153 (the owner, 2026-11-30: "is it possible to repeat experiment with fast state and normal weights but for
# CNN? the idea is to train it to predict next frame out of dreams (it's never see real frame) through backprop and
# changing state - so there is no encoder and decoder - CNN kinda handles both parts"; then: "yes lets do this"):
# vm-00131 and vm-00132 with a CNN in place of the transformer (dev/dream_cnn.py, PyTorch). The net is given the last
# 8 frames of its own dream, each with an offset, and gives the next frame; the real frame is only the target. The
# loss's gradient changes the weights (the usual rate) and, at every tick, the offsets of the window's newest frame.
#   CD   7 extra channels for the offset, the newest place corrected, step .1 (the owner's idea in the form I proposed)
#   CP   no extra channel: the offset on the picture's pixels alone (mine)
#   CN   no correction: a dream nothing corrects (the floor)
#   CS   the window holds the real frames: the same net as a plain next-frame predictor (the ceiling; mine)
#   YCD, YCS   CD and CS a second time with the same seed (mine: how far two runs of one life differ)
#   SEED=2     CD, CP and CS on a second seed (mine)
# The disc world (configs/W1_discs.json's world), seed 1, 60k ticks, then 2,200 with the weights frozen; true dreams of
# 200 ticks every 50 ticks from tick 57,800 on. GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID,
# under MPS. Outputs go to ~/data/research/visual-motor-agent/exp_00140/.
#
# Usage:
#   make runs CARD=1 ARMS="CD CP"       — the lives named, together on one card (a life alone: about 25 minutes)
#   make score CARD=1                   — the exam (the regular part, the course, the drift part) through the adapter,
#                                         and each life's own world on 64 starts
#   make table                          — the lives as vm-00132's: the pictures, the things in them over the life and
#                                         with the weights frozen, the true dreams, a dreamed disc's course (no GPU)
#   make exam                           — the exam's drift tables beside vm-00120's OD (no GPU)
#   make video [SEED=2 ARMS="CD CP CS"] — exp_00140/videos/ (seed 2: the names end in _s2): cnn_life.mp4 (the world beside each life's picture: the
#                                         first and last 160 ticks one by one, every 100th between), cnn_dreams.mp4
#                                         (true dreams beside the world, 60 ticks each), cnn_whole_dreams.mp4 (three
#                                         whole dreams of 200 ticks)
#   make images                         — images/ for the README (no GPU)
#   make test                           — tests/test_dream_cnn.py

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00140
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
CARD ?= 1
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) $(MPS)
T = $(G) OMP_NUM_THREADS=8 $(TORCH) dream_cnn.py
TICKS ?= 60000
AFTER = 2200
STEPS = $(shell expr $(TICKS) + $(AFTER))
FROM = $(shell expr $(TICKS) - $(AFTER))
SEED ?= 1
ARMS ?= CD CP CN CS
SET_CD = --tok 0.1 --extra 7
SET_CP = --tok 0.1 --extra 0
SET_CN = --tok 0 --extra 0
SET_CS = --tok 0 --extra 0 --sees 1
# a second run of the same life (the same seed and settings; a life on a card does not repeat bit for bit)
SET_YCD = $(SET_CD)
SET_YCS = $(SET_CS)
END = --steps $(STEPS) --freeze_at $(TICKS) --dreams 50 200 --dreams_from $(FROM)
r = $(foreach a,$(1),$(OUT)/$(a)_s$(SEED))
RUNS = $(call r,$(ARMS))
OD = $(D)/exp_00139/OD_s$(SEED)

LAB_CD = "corrected, 7 extra channels (CD)"
LAB_CP = "corrected, the pixels alone (CP)"
LAB_CN = "no correction (CN)"
LAB_CS = "sees its frames (CS)"
LABELS = $(foreach a,$(ARMS),$(LAB_$(a)))
SHORT_CD = "corrected, extra (CD)"
SHORT_CP = "corrected, pixels (CP)"
SHORT_CN = "no correction (CN)"
SHORT_CS = "sees its frames (CS)"
DREAMERS ?= CD CP CS
SUF = $(if $(filter 1,$(SEED)),,_s$(SEED))

.PHONY: runs score table exam video images test

runs:
	mkdir -p $(OUT)
	cd $(DEV) && ( $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s$(SEED)/true_dreams.npz ] || $(T) life --config configs/W1_discs.json --seed $(SEED) $(END) $(SET_$(a)) $(MORE_$(a)) -o $(OUT)/$(a)_s$(SEED) > $(OUT)/$(a)_s$(SEED).log 2>&1; } & ) wait )

score:
	cd $(DEV) && $(foreach a,$(ARMS),$(T) score $(OUT)/$(a)_s$(SEED) --set work --parts regular course drift >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1 && \
	  $(T) score $(OUT)/$(a)_s$(SEED) --set home --home-starts 64 --name home64 --parts regular course drift >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1 &&) true

table:
	cd $(DEV) && $(PY) pred_show.py table $(RUNS) && $(PY) pred_show.py things $(RUNS) && $(PY) pred_show.py things $(RUNS) --after && \
	  $(PY) pred_show.py dreams $(RUNS) && $(PY) pred_show.py course $(RUNS)

exam:
	cd $(DEV) && $(PY) wm_measures.py drift "$(OD):OD (vm-00120)" $(foreach a,$(ARMS),"$(OUT)/$(a)_s$(SEED)/wm:$(a)")

video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && $(PY) pred_show.py video $(RUNS) --every 100 --head 160 --cols 2 --labels $(LABELS) -o $(OUT)/videos/cnn_life$(SUF).mp4 && \
	  $(PY) pred_show.py dream_video $(call r,$(DREAMERS)) --when life --pick 6 --length 60 --cols 3 --labels $(foreach a,$(DREAMERS),$(LAB_$(a))) -o $(OUT)/videos/cnn_dreams$(SUF).mp4 && \
	  $(PY) pred_show.py dream_video $(call r,CD) --when life --pick 3 --cols 1 --labels $(LAB_CD) -o $(OUT)/videos/cnn_whole_dreams$(SUF).mp4

images:
	mkdir -p images
	cd $(DEV) && $(PY) pred_show.py curves $(RUNS) -o $(CURDIR)/images/errors.png && \
	  $(PY) pred_show.py sheet $(RUNS) --ticks 1000 5000 20000 40000 59900 60000 --labels $(foreach a,$(ARMS),$(SHORT_$(a))) -o $(CURDIR)/images/sheet.png && \
	  $(PY) pred_show.py dream_curves $(call r,$(DREAMERS)) --labels $(foreach a,$(DREAMERS),$(LAB_$(a))) -o $(CURDIR)/images/dream_reach.png && \
	  $(PY) pred_show.py dream_sheet $(call r,$(DREAMERS)) --nth 20 --when life --labels $(foreach a,$(DREAMERS),$(SHORT_$(a))) -o $(CURDIR)/images/dreams.png && \
	  $(PY) pred_show.py sheet $(foreach a,CD CP CS,$(OUT)/$(a)_s2) --ticks 60000 60500 61000 61500 62000 62200 --labels $(foreach a,CD CP CS,$(SHORT_$(a))) -o $(CURDIR)/images/frozen_s2.png

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_dream_cnn.py -q
