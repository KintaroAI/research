# Makefile for experiment vm-00146-attention-tube
#
# Task 00159 (the owner, 2026-12-07: "lets do masking"). Masked attention: a tube through the past
# (model.attn_tube = W: a token reads every earlier token of its own tick, and of earlier ticks only the body, the move
# and the tokens that hold or predict something within (W - 1) / 2 cells of what it predicts itself). The one watching
# transformer (configs/W1_discs.json) in the disc world slowed 4 times (env.slow = 4), a window of 16 ticks
# (model.ctx = 16), 240k ticks, seed 1, a checkpoint every 5k ticks: vm-00144's OD4Mx with the tube.
#   T3_s1   model.attn_tube = 3   the RTX 4090
#   T1_s1   model.attn_tube = 1   the RTX 3090
# The baseline is at hand in two runs: exp_00144/OD4Mx_s1 and the first 240k ticks of exp_00145/OD4Mxx_s1.
# Every checkpoint 10k ticks apart is scored on the exam, which reads the slowed world at every 4th world tick
# (wm_measures.Exam(fine=), Fine), so its numbers count in ticks of the world not slowed. GPUs: 0 = RTX 3090,
# 1 = RTX 4090 under CUDA_DEVICE_ORDER=PCI_BUS_ID. Outputs go to ~/data/research/visual-motor-agent/exp_00146/.
#
# Usage:
#   make life ARM=T3 CARD=1                        — one life on the card named
#   make lives                                     — both lives, each on its own card
#   make score [ARMS="T3 T1"] [STEPS="20000 ..."] [CARD=0]  — the exam at the life's ticks named (by default every 10k
#                                                    ticks), 16 dreamed ticks of the world not slowed; a score at hand is kept
#   make time [CARD=1] [WINDOWS="16 32 64"]        — stage 2: one update of 8 windows and a dream step timed alone on the
#                                                    card (bench_attn.py), full attention, the tube (the pairs not
#                                                    computed, and computed and masked), and the tube with model.attn_ages
#   make test                                      — the tube's tests, the ring's, the dream step's (a free card)
#
# While the lives ran, a scratch script (exp_00146/scratch/follow146.sh) called `make score` for each checkpoint as it
# appeared. The lives and every score ran with stage 1's library (the masked weights zero, every pair computed); with
# stage 2 in dev/ a model with a tube computes the allowed pairs only (the same numbers to rounding: tests/test_attn_tube.py).

DEV = ../dev
PY = ./venv/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00146
CARD ?= 0
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD)
ARM ?= T3
ARMS ?= T3 T1
SEED ?= 1
TICKS ?= 240000
TUBE_T3 = 3
TUBE_T1 = 1
TUBE_T5 = 5
LONG = $(shell seq 10000 10000 $(TICKS))
HORIZON ?= 16
PARTS = --parts regular course drift --horizon $(HORIZON)

WINDOWS ?= 16 32 64
# tube, ages, and --dense for the masked dense attention of stage 1
VARIANTS = "0 0" "3 0" "1 0" "5 0" "3 0 --dense" "1 0 --dense" "5 0 --dense" "3 -1" "1 -1" "5 -1" "3 4" "1 4"

.PHONY: lives life score time test

lives:
	$(MAKE) life ARM=T3 CARD=1 & $(MAKE) life ARM=T1 CARD=0 & wait

life:
	mkdir -p $(OUT)
	cd $(DEV) && { [ -e $(OUT)/$(ARM)_s$(SEED)/ckpt_final.bin ] || env $(G) $(PY) lifetime.py --config configs/W1_discs.json --seed $(SEED) --set name=$(ARM) --set env.slow=4 --set online.steps=$(TICKS) --set online.pred_score=1 --set model.ctx=16 --set model.attn_tube=$(TUBE_$(ARM)) --set online.save_every=5000 -o $(OUT)/$(ARM)_s$(SEED) > $(OUT)/$(ARM)_s$(SEED).log 2>&1; }

score:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(or $(STEPS),$(LONG)),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$$(printf %08d $(s))_pair_work.json ] || env $(G) $(PY) wm_measures.py score $(OUT)/$(a)_s$(SEED) --step $(s) --decode pair $(PARTS) --chunk 16 >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true

time:
	mkdir -p $(OUT)/timing
	cd $(DEV) && for ctx in $(WINDOWS); do for v in $(VARIANTS); do set -- $$v; \
	  env $(G) $(PY) bench_attn.py --ctx $$ctx --tube $$1 --ages $$2 $$3 --n 20 2>&1 | tail -1 | tee -a $(OUT)/timing/make_time.jsonl; done; done

test:
	cd $(DEV) && env $(G) OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_attn_tube.py tests/test_ring.py tests/test_eval_dream.py tests/test_attn_regions.py tests/test_watch.py tests/test_drift.py -q
