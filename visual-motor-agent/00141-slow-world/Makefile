# Makefile for experiment vm-00141-slow-world
#
# Task 00154 (the owner, 2026-11-30: "we need a model to predict 100 ticks ahead ... each tick takes around 1 or 2 ms.
# which means moving stuff in our worlds should move much slower"; "maybe slowing down a bit will allow us to estimate
# how model will adjust"; to my proposal of a dial and a judging at equal distance: "yes please"). The disc world slowed
# 4 and 16 times (env.slow: every speed divided), 60k ticks a life, seed 1:
#   OD4, OD16     the transformer on patches (configs/W1_discs.json)
#   CS4, CS16     the CNN that sees (vm-00140's CS)
#   CS4w, CS16w   the same CNN, its window's 8 frames 4 and 16 ticks apart (mine)
#   CS4L, OD4L    the world slowed 4 times with a window 4 times longer, 32 ticks (the owner, on the first results:
#                 "lets for 4x slower world add 4x longer window to compare it with 1x speed"): the CNN with --window 32,
#                 the transformer with model.ctx = 32
# Beside them the lives not slowed: vm-00120's OD (scored in exp_00139/OD_s1) and vm-00140's CS (exp_00140/CS_s1).
# The exam reads a slowed world at every 4th or 16th world tick (wm_measures.Exam(fine=), Fine), so its numbers count in
# ticks of the world not slowed. GPUs: 0 = RTX 3090, 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID, under MPS.
# Outputs go to ~/data/research/visual-motor-agent/exp_00141/.
#
# Usage:
#   make cnn CARD=1 ARMS="CS4 CS16 CS4w CS16w"   — the CNN lives named, together on one card (about 20 minutes; CS4L 30)
#   make uni CARD=0 ARMS="OD4 OD16"              — the transformer's lives, together on one card (about 50 minutes;
#                                                  OD4L alone on the RTX 4090: 3 hours)
#   make score CARD=1 ARMS="CS4 ..."             — the exam and each life's own world, 16 dreamed ticks of the world not
#                                                  slowed (a CNN life: a minute; OD4L: see the README)
#   make soft CARD=1                             — the CNN lives' exam again with the soft dream (--decode mean), and
#                                                  vm-00140's CS the same way (into this experiment's folder)
#   make young CARD=1                            — vm-00140's CS at 10k and 20k ticks of its life, 16 dreamed ticks
#   make ages CARD=1 ARMS="CS4 CS4w CS4L CS16 CS16w"   — the slowed lives' exam at 20k and 40k ticks of their lives
#                                                  (the transformer's: make ages CARD=0 ARMS="OD4 OD16")
#   make timing CARD=0                           — the owner's question: the transformer smaller, 300 to 400 ticks each,
#                                                  one after another on a free card
#   make table [SET=home64]                      — the drift part's tables beside the lives not slowed (no GPU)
#   make images                                  — images/drift_cnn.png, images/drift_uni.png (no GPU)
#   make test                                    — tests/test_dream_cnn.py, tests/test_watch.py, tests/test_drift.py
#
# The README's tables, the counts without a model (the turns a life sees, the ruler through a window's own frames in
# one go and rolled a tick at a time) and images/dreams.png were made by scratch scripts in exp_00141/scratch
# (gen141.py, meet141.py, window141.py, rolled141.py, strip141.py; not in the repository).

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00141
MPS ?= CUDA_MPS_PIPE_DIRECTORY=/tmp/claude-1000/mps_pipe
CARD ?= 1
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) $(MPS)
T = $(G) OMP_NUM_THREADS=8 $(TORCH) dream_cnn.py
SEED ?= 1
TICKS ?= 60000
SLOW_OD4 = 4
SLOW_OD16 = 16
SLOW_CS4 = 4
SLOW_CS16 = 16
SLOW_CS4w = 4
SLOW_CS16w = 16
SLOW_CS4L = 4
SLOW_OD4L = 4
SEES = --tok 0 --extra 0 --sees 1
SET_CS4 = $(SEES)
SET_CS16 = $(SEES)
SET_CS4w = $(SEES) --stride 4
SET_CS16w = $(SEES) --stride 16
SET_CS4L = $(SEES) --window 32
MORE_OD4L = --set model.ctx=32
CHUNK_OD4L = 8
ARMS ?= CS4 CS16 CS4w CS16w
CNN ?= CS4 CS16 CS4w CS16w CS4L
HORIZON ?= 16
CHUNK ?= 64
SET ?= work
is_od = $(filter OD%,$(1))
PARTS = --parts regular course drift --horizon $(HORIZON)
# the timing runs: name and what is set beside env.slow=4 (ticks, the log's and the checkpoint's step, the model)
TIME_L8c8 = 400 200
TIME_L4c8 = 400 200 --set model.n_layer=4
TIME_L2c8 = 400 200 --set model.n_layer=2
TIME_L8c32 = 300 150 --set model.ctx=32
TIME_L4c32 = 300 150 --set model.ctx=32 --set model.n_layer=4
TIME_L8d64c32 = 300 150 --set model.ctx=32 --set model.d_model=64 --set model.d_ff=256
TIME_L8p16c32 = 300 150 --set model.ctx=32 --set model.patch=16 --set model.uni_pyr=2
TIMED = L8c8 L4c8 L2c8 L8c32 L4c32 L8d64c32 L8p16c32

.PHONY: cnn uni score soft young ages timing table images test

cnn:
	mkdir -p $(OUT)
	cd $(DEV) && ( $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s$(SEED)/ckpt_final.pt ] || $(T) life --config configs/W1_discs.json --seed $(SEED) --steps $(TICKS) --set env.slow=$(SLOW_$(a)) $(SET_$(a)) -o $(OUT)/$(a)_s$(SEED) > $(OUT)/$(a)_s$(SEED).log 2>&1; } & ) wait )

uni:
	mkdir -p $(OUT)
	cd $(DEV) && ( $(foreach a,$(ARMS),{ [ -e $(OUT)/$(a)_s$(SEED)/ckpt_final.bin ] || env $(G) $(PY) lifetime.py --config configs/W1_discs.json --seed $(SEED) --set name=$(a) --set env.slow=$(SLOW_$(a)) --set online.steps=$(TICKS) --set online.pred_score=1 $(MORE_$(a)) -o $(OUT)/$(a)_s$(SEED) > $(OUT)/$(a)_s$(SEED).log 2>&1; } & ) wait )

score:
	cd $(DEV) && $(foreach a,$(ARMS),$(if $(call is_od,$(a)),\
	  env $(G) $(PY) wm_measures.py score $(OUT)/$(a)_s$(SEED) --step $(TICKS) --decode pair $(PARTS) --chunk $(or $(CHUNK_$(a)),$(CHUNK)) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1 && \
	  env $(G) $(PY) wm_measures.py score $(OUT)/$(a)_s$(SEED) --step $(TICKS) --decode pair --set home --home-starts 64 --name home64 $(PARTS) --chunk $(or $(CHUNK_$(a)),$(CHUNK)) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1 &&,\
	  $(T) score $(OUT)/$(a)_s$(SEED) --set work $(PARTS) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1 && \
	  $(T) score $(OUT)/$(a)_s$(SEED) --set home --home-starts 64 --name home64 $(PARTS) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1 &&)) true

soft:
	mkdir -p $(OUT)/CS_s$(SEED)/wm
	cd $(DEV) && $(T) score $(D)/exp_00140/CS_s$(SEED) --set work $(PARTS) --decode mean --out $(OUT)/CS_s$(SEED)/wm && \
	  $(foreach a,$(CNN),$(T) score $(OUT)/$(a)_s$(SEED) --set work $(PARTS) --decode mean >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1 &&) true

young:
	mkdir -p $(OUT)/CS_s$(SEED)/wm
	cd $(DEV) && $(foreach s,10000 20000,$(T) score $(D)/exp_00140/CS_s$(SEED) --step $(s) --set work $(PARTS) --out $(OUT)/CS_s$(SEED)/wm &&) true

ages:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,20000 40000,$(if $(call is_od,$(a)),\
	  env $(G) $(PY) wm_measures.py score $(OUT)/$(a)_s$(SEED) --step $(s) --decode pair $(PARTS) --chunk $(or $(CHUNK_$(a)),$(CHUNK)) >> $(OUT)/$(a)_s$(SEED).ages.log 2>&1 &&,\
	  $(T) score $(OUT)/$(a)_s$(SEED) --step $(s) --set work $(PARTS) >> $(OUT)/$(a)_s$(SEED).ages.log 2>&1 &&))) true

timing:
	mkdir -p $(OUT)/pilot
	cd $(DEV) && $(foreach t,$(TIMED),env $(G) $(PY) lifetime.py --config configs/W1_discs.json --seed 1 --set name=$(t) --set env.slow=4 --set online.steps=$(word 1,$(TIME_$(t))) --set online.log_every=$(word 2,$(TIME_$(t))) --set online.save_every=$(word 1,$(TIME_$(t))) $(wordlist 3,9,$(TIME_$(t))) -o $(OUT)/pilot/t_$(t) > $(OUT)/pilot/t_$(t).log 2>&1 &&) true
	@cd $(OUT)/pilot && for t in $(TIMED); do echo "$$t: $$(tail -n 1 t_$$t/metrics.jsonl | cut -c1-60)"; done

table:
	cd $(DEV) && $(PY) wm_measures.py drift "$(D)/exp_00139/OD_s$(SEED):OD" "$(OUT)/OD4_s$(SEED)/wm:OD4" "$(OUT)/OD16_s$(SEED)/wm:OD16" "$(OUT)/OD4L_s$(SEED)/wm:OD4L" --set $(SET) && \
	  $(PY) wm_measures.py drift "$(D)/exp_00140/CS_s$(SEED)/wm:CS" "$(OUT)/CS4_s$(SEED)/wm:CS4" "$(OUT)/CS16_s$(SEED)/wm:CS16" "$(OUT)/CS4w_s$(SEED)/wm:CS4w" "$(OUT)/CS16w_s$(SEED)/wm:CS16w" "$(OUT)/CS4L_s$(SEED)/wm:CS4L" --set $(SET)

images:
	mkdir -p images
	cd $(DEV) && $(PY) wm_measures.py drift "$(D)/exp_00140/CS_s$(SEED)/wm:CS, not slowed" "$(OUT)/CS4_s$(SEED)/wm:CS4, slowed 4" "$(OUT)/CS4L_s$(SEED)/wm:CS4L, slowed 4, window 32" "$(OUT)/CS16_s$(SEED)/wm:CS16, slowed 16" "$(OUT)/CS16w_s$(SEED)/wm:CS16w, slowed 16, spread" -o $(CURDIR)/images/drift_cnn.png && \
	  $(PY) wm_measures.py drift "$(D)/exp_00139/OD_s$(SEED):OD, not slowed" "$(OUT)/OD4_s$(SEED)/wm:OD4, slowed 4" "$(OUT)/OD4L_s$(SEED)/wm:OD4L, slowed 4, window 32" "$(OUT)/OD16_s$(SEED)/wm:OD16, slowed 16" -o $(CURDIR)/images/drift_uni.png

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_dream_cnn.py tests/test_watch.py tests/test_drift.py -q
