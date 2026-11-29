# Makefile for experiment vm-00133-predicted-corrections
#
# Task 00146 (the owner, 2026-11-28: "do you want to try this idea (pulling uncorrected tokens towards their corrected
# version)?"): can the correction of a life's input tokens be known before the real frame arrives, and does a true dream
# that gives itself the predicted correction hold longer? Step one, on weights that exist: no new life.
# The last weights of vm-00132's H7b, H7bL and H7bX (one life at 20k, 100k and 300k ticks, its tokens corrected once, a tick
# later) run on with no weight step (ppo.lr = 0) on their disc world from the first tick for 6,200 ticks, the tokens corrected
# as they lived; the frames as given and the offsets every tick left the window with are kept (online.tok_dump).
#   P7, PL, PX   the weights of H7b, H7bL, H7bX
# tok_predict.py fits a linear predictor of a tick's offsets from the model's own dreamed frames of the tick before, the tick
# and the tick after (the first 4,000 ticks) and makes true dreams from windows of the other ticks, plain and with the
# predicted offsets.
# GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID, under MPS.
# Outputs go to ~/data/research/visual-motor-agent/exp_00133/.
#
# Usage:
#   make runs CARD=1      — the three runs with frozen weights
#   make fit              — the predictor: the share of the offsets it explains (no GPU)
#   make dreams CARD=1    — the true dreams, plain and with the predicted offsets
#   make table            — the dreams read: the discs held by dreamed tick, the way gone on the course (no GPU)
#   make images           — images/dream_reach.png, dreams.png (no GPU)

DEV = ../dev
PY = ./venv/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00133
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
G = CUDA_DEVICE_ORDER=PCI_BUS_ID $(MPS)
CARD ?= 1
ARMS ?= P7 PL PX
FROM_P7 = $(D)/exp_00132/H7b_s1/ckpt_final.bin
FROM_PL = $(D)/exp_00132/H7bL_s1/ckpt_final.bin
FROM_PX = $(D)/exp_00132/H7bX_s1/ckpt_final.bin
TICKS = 6200
CFG = configs/W1_discs.json
DREAM = --set online.mix=1 --set online.mix_live=1 --set online.batch=1 --set online.mix_record=160
KEEP = --set online.pred_score=1 --set online.pred_record=160 --set online.pred_every=20
RUNS = $(foreach a,$(ARMS),$(OUT)/$(a)_s1)
BOTH = $(foreach a,$(ARMS),$(OUT)/$(a)_s1/predict/plain $(OUT)/$(a)_s1/predict/guess)

.PHONY: runs fit dreams table images

runs:
	mkdir -p $(OUT)
	cd $(DEV) && ( $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s1/ckpt_final.bin ] || env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) lifetime.py --config $(CFG) --seed 1 --init $(FROM_$(a)) --set name=$(a) --set ppo.lr=0 --set online.steps=$(TICKS) $(DREAM) --set online.tok=0.1 --set 'online.tok_at=[7]' --set online.tok_dump=6100 $(KEEP) --set online.save_every=100000 -o $(OUT)/$(a)_s1 > $(OUT)/$(a)_s1.log 2>&1; } & ) wait )

fit:
	cd $(DEV) && $(PY) tok_predict.py fit $(RUNS)

dreams:
	cd $(DEV) && env $(G) CUDA_VISIBLE_DEVICES=$(CARD) $(PY) tok_predict.py dream $(RUNS) --length 60

table:
	cd $(DEV) && $(PY) pred_show.py course $(foreach a,H7b H7bL H7bX,$(D)/exp_00132/$(a)_s1) && \
	  $(PY) pred_show.py dreams $(BOTH) && $(PY) pred_show.py course $(BOTH)

images:
	cd $(DEV) && $(PY) pred_show.py dream_curves $(BOTH) --when life -o $(CURDIR)/images/dream_reach.png \
	  --labels "20k ticks, plain" "20k, with the predicted correction" "100k, plain" "100k, predicted" "300k, plain" "300k, predicted"
