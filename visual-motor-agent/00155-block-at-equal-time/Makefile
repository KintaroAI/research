# Makefile for experiment vm-00155-block-at-equal-time
#
# Task 00169 (the owner, 2026-12-14, to my list after vm-00154: "lets do 120k ticks"). vm-00154's block of 8 frames in
# one pass (dev/latent_wm.py --tokens 16 --block 8 --wide 1, the code as tagged in exp/vm-00154) run for 120,000 ticks,
# seeds 1 and 2, in the disc world with variety (--set env.renew=500), a checkpoint every 5k: BW120_s1, BW120_s2, each
# alone on a card. They are read against vm-00154's lives of SD (the same model taught on its own dreamed steps,
# 60,000 ticks; exp_00154/SD_s1, SD_s2) at equal time: SD at T ticks against the block at rho x T, rho the cost of a
# tick of SD over a tick of the block, measured here with each arm alone on a card.
# The lives need a CUDA PyTorch: TORCH (~/venvs/vm-gpu/bin/python). Cards: 0 the RTX 3090, 1 the RTX 4090 (under
# CUDA_DEVICE_ORDER=PCI_BUS_ID). Outputs go to ~/data/research/visual-motor-agent/exp_00155/.
#
# Usage:
#   make timing [CARD=1]              — S, SD, BW and R, one after another alone on a card, 4,000 ticks each
#                                       (exp_00155/timing/card<CARD>/); the cost is read from their logs by tables155.py
#   make full [CARD=1]                — the cost with the card full: 2 and then 4 lives of one arm at once, 3,000 ticks
#                                       each (exp_00155/timing/full/card<CARD>/); added on the report reader's finding
#   make util                         — how busy each card is during a life of SD and of the block alone on it
#                                       (nvidia-smi sampled twice a second; exp_00155/timing/util/)
#   make life SEED=1 [CARD=1]         — one block life of 120,000 ticks
#   make score SEED=1 [CARD=1]        — a block life at its checkpoints from 55k to 120k on the four exams
#   make sd [CARD=0]                  — SD's two lives of vm-00154 at 15k to 30k ticks on the three spare exams (the
#                                       rest is scored in exp_00154: 35k to 60k on four exams, the first half on
#                                       the working exam)
#   make tables ; make images ; make video — the report with its tables and the recount; its picture; the film
#   make test                         — the block's tests (no GPU)

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00155
SD = $(D)/exp_00154
SC = $(OUT)/scratch
SEED ?= 1
CARD ?= 1
TICKS ?= 120000
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD)
T = $(G) OMP_NUM_THREADS=8 $(TORCH)
BASE = --config configs/W1_discs.json --tokens 16 --set env.renew=500
set_S =
set_SD = --ahead 8
set_BW = --block 8 --wide 1
set_R = --block 8 --echo 1
STEPS = 55000 60000 65000 70000 75000 80000 85000 90000 95000 100000 105000 110000 115000 120000
EXAMS = work spare3001 spare3002 spare3003
SOURCE = `exp/vm-00155` (code: `visual-motor-agent/dev/`, unchanged since `exp/vm-00154`; the lives ran `dev/latent_wm.py` as kept in `exp_00155/src/`)

.PHONY: timing full util life score sd tables images video test

# one after another: nothing else may run on the card meanwhile
timing:
	mkdir -p $(OUT)/timing/card$(CARD)
	cd $(DEV) && $(foreach a,S SD BW R,env $(T) latent_wm.py life $(BASE) --seed 1 --steps 4000 --save_every 4000 $(set_$(a)) -o $(OUT)/timing/card$(CARD)/$(a) > $(OUT)/timing/card$(CARD)/$(a).log 2>&1 &&) true

full:
	sh $(SC)/full.sh $(CARD)

util:
	sh $(SC)/util.sh

life:
	mkdir -p $(OUT)
	cd $(DEV) && { [ -e $(OUT)/BW120_s$(SEED)/ckpt_final.pt ] || env $(T) latent_wm.py life $(BASE) --seed $(SEED) --steps $(TICKS) --save_every 5000 $(set_BW) -o $(OUT)/BW120_s$(SEED) > $(OUT)/BW120_s$(SEED).log 2>&1; }

score:
	cd $(DEV) && $(foreach x,$(EXAMS),env $(T) $(SC)/exams155.py $(x) BW120_s$(SEED) --steps $(STEPS) >> $(OUT)/BW120_s$(SEED).exams.log 2>&1 &&) true

sd:
	cd $(DEV) && $(foreach x,spare3001 spare3002 spare3003,env $(T) $(SC)/exams155.py $(x) SD_s1 SD_s2 --steps 15000 20000 25000 30000 --runs $(SD) >> $(OUT)/SD.exams.log 2>&1 &&) true

# the report's tables (scratch/tables155.md), the recount by other code, the readings made on the report reader's
# findings (after155.md), the report built from its text and tables, and the check that every number of the report's
# prose stands in a table. SOURCE must hold no apostrophe.
tables:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/tables155.py --json $(SC)/tables155.json > $(SC)/tables155.md
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/check155.py $(SC)/tables155.json > $(SC)/checks155.txt && cat $(SC)/checks155.txt
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/after155.py --json $(SC)/after155.json > $(SC)/after155.md
	cd $(DEV) && $(PY) $(SC)/build155.py $(CURDIR)/README.md --source '$(SOURCE)'
	cd $(DEV) && $(PY) $(SC)/prose155.py $(CURDIR)/README.md

images:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/images155.py $(SC)/tables155.json $(CURDIR)/images

# the film: four stretches of a world no life has seen (spare seed 3001): SD at 30k and 60k ticks, the block at 60k
# and 120k, beside the world (on the CPU)
video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 $(PY) $(SC)/video155.py -o $(OUT)/videos/block_at_equal_time.mp4 --starts 4

test:
	cd $(DEV) && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_block.py tests/test_block_more.py tests/test_echo_more.py tests/test_latent_wm.py -q
