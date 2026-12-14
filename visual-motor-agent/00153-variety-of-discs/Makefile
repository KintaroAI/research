# Makefile for experiment vm-00153-variety-of-discs
#
# Task 00166 (my proposal of 2026-12-13, the owner: "yes please"). In the watched disc world a disc's size is drawn once
# and kept for ever: a life sees two food discs and two poison discs, and its level on the exam goes with its own two
# sizes (vm-00145). env.renew = 500: every 500 ticks one disc is replaced by a new one of its kind (a new radius, place
# and heading), the discs in turn, so that a life of 60k ticks is shown 62 food discs and 61 poison discs.
#   CP   the CNN that sees, a window of 8 frames (dev/dream_cnn.py; vm-00150's F8), the world as it is
#   CV   the same, env.renew=500
#   TP   the universal model watching, one transformer (dev/lifetime.py, configs/W1_discs.json; vm-00120's OD), as it is
#   TV   the same, env.renew=500
# 60k ticks, a checkpoint every 5k, seeds 1 and 2, one run each: 8 lives. The exam is the world without replacements,
# the same recorded ticks for every life. The CNN lives run on the RTX 3090 (card 0) and need a CUDA PyTorch (TORCH);
# the transformer lives run on the RTX 4090 (card 1). Outputs go to ~/data/research/visual-motor-agent/exp_00153/.
#
# Usage:
#   make pilot                                   — every life for 3,000 ticks, four a card (exp_00153/pilot/)
#   make life ARM=CV [SEED=1]                    — one life
#   make lives [SEEDS="1 2"] [ARMS="CP CV TP TV"] — the lives, all at once (four a card)
#   make score ARM=CV [SEED=1] [STEPS="35000 ..."] — one life at the checkpoints of the second half: the working exam
#                                                  (regular, drift), then every exam of the plan read by both rules
#                                                  (scratch/exams153.py): the working exam again, three spares, six of
#                                                  one food size each, the home sets (a life with variety: the discs
#                                                  it has at each checkpoint)
#   make scores [SEEDS=..] [ARMS=..]             — the same for every life, a process a life
#   make tables ; make images ; make video       — the report with its tables, the recount and the looks; its pictures; the film
#   make early                                   — the CNN lives' first-half checkpoints on the working exam (a look, on the CPU)
#   make test                                    — tests/test_renew.py and the tests of the files it touches

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00153
SC = $(OUT)/scratch
RENEW ?= 500
ARM ?= CV
ARMS ?= CP CV TP TV
SEED ?= 1
SEEDS ?= 1 2
TICKS ?= 60000
SAVE ?= 5000
HALF = 35000 40000 45000 50000 55000 60000
STEPS ?= $(HALF)
# an arm's card by its model (C: the RTX 3090, T: the RTX 4090), its world by its last letter
card = $(if $(filter C%,$(1)),0,1)
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(call card,$(1))
world = $(if $(filter %V,$(1)),--set env.renew=$(RENEW),)
run = $(OUT)/$(1)_s$(2)
# the card a transformer life is scored on (its life ran on card 1)
TCARD ?= 1
G_T = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(TCARD)
CNN = --sees 1 --tok 0 --extra 0 --window 8 --save_every $(SAVE)
SOURCE = `exp/vm-00153` (code: `visual-motor-agent/dev/`; the lives ran `dev/world/watch_world.py` as kept in `exp_00153/src/watch_world_lives.py`. After the lives a waiting disc was made to keep the radius drawn for it; no disc waited in these lives, and a test pins their worlds to the bit. The scoring was changed on the findings of the reader of the code before any table: section 9)
pad = $$(printf %08d $(1))

.PHONY: pilot lives life score scores tables early images video test

pilot:
	mkdir -p $(OUT)/pilot
	$(MAKE) lives TICKS=3000 SAVE=1000 OUT=$(OUT)/pilot

lives:
	printf '%s\n' $(foreach s,$(SEEDS),$(foreach a,$(ARMS),$(a):$(s))) | xargs -P 8 -I{} sh -c 'x={}; $(MAKE) life ARM=$${x%%:*} SEED=$${x##*:}'

life:
	mkdir -p $(OUT)
ifneq ($(filter C%,$(ARM)),)
	cd $(DEV) && { [ -e $(call run,$(ARM),$(SEED))/ckpt_final.pt ] || env $(call G,$(ARM)) OMP_NUM_THREADS=4 $(TORCH) dream_cnn.py life --config configs/W1_discs.json --seed $(SEED) --steps $(TICKS) $(CNN) $(call world,$(ARM)) -o $(call run,$(ARM),$(SEED)) > $(call run,$(ARM),$(SEED)).log 2>&1; }
else
	cd $(DEV) && { [ -e $(call run,$(ARM),$(SEED))/ckpt_final.bin ] || env $(call G,$(ARM)) $(PY) lifetime.py --config configs/W1_discs.json --seed $(SEED) --set name=$(ARM) --set online.steps=$(TICKS) --set online.save_every=$(SAVE) $(call world,$(ARM)) -o $(call run,$(ARM),$(SEED)) > $(call run,$(ARM),$(SEED)).log 2>&1; }
endif

# one life: the working exam with the project's standard numbers (RUN/wm/step_<N>_pair_work.json), then every exam of
# the plan read by both rules (exp_00153/exams/<EXAM>/<LIFE>_<step>.npz and .json). What is at hand is kept.
# PART: all, or a (the standard numbers, the working exam, the spares, the home sets) or b (the exams of one size).
EXAMS_A = work spare3001 spare3002 spare3003 home $(if $(filter %V,$(ARM)),start,)
EXAMS_B = size80 size86 size92 size98 size104 size109
PART ?= all
EX = $(if $(filter a,$(PART)),$(EXAMS_A),$(if $(filter b,$(PART)),$(EXAMS_B),$(EXAMS_A) $(EXAMS_B)))
score:
ifneq ($(filter C%,$(ARM)),)
	cd $(DEV) && $(foreach s,$(STEPS),{ [ -e $(call run,$(ARM),$(SEED))/wm/step_$(call pad,$(s))_pair_work.json ] || env $(call G,$(ARM)) OMP_NUM_THREADS=4 $(TORCH) dream_cnn.py score $(call run,$(ARM),$(SEED)) --step $(s) --parts regular drift >> $(call run,$(ARM),$(SEED)).wm.log 2>&1; } &&) true
	cd $(DEV) && $(foreach x,$(EX),env $(call G,$(ARM)) OMP_NUM_THREADS=4 $(TORCH) $(SC)/exams153.py $(x) $(ARM)_s$(SEED) --steps $(STEPS) >> $(call run,$(ARM),$(SEED)).exams.log 2>&1 &&) true
else
ifneq ($(PART),b)
	cd $(DEV) && $(foreach s,$(STEPS),{ [ -e $(call run,$(ARM),$(SEED))/wm/step_$(call pad,$(s))_pair_work.json ] || env $(G_T) $(PY) wm_measures.py score $(call run,$(ARM),$(SEED)) --step $(s) --decode pair --parts regular drift --chunk 64 >> $(call run,$(ARM),$(SEED)).wm.log 2>&1; } &&) true
endif
	cd $(DEV) && $(foreach x,$(EX),env $(G_T) OMP_NUM_THREADS=4 $(PY) $(SC)/exams153.py $(x) $(ARM)_s$(SEED) --steps $(STEPS) >> $(call run,$(ARM),$(SEED)).exams$(PART).log 2>&1 &&) true
endif

# every life, a process a life: the CNN lives on card 0, the transformer lives two a card (seed 1's on card 0, seed 2's
# on card 1). A scoring process of the transformer holds about 7.7 GB of a card with windows of 64 (--chunk 64): four
# at once ran a 24 GB card out of memory here, so no more than two a card.
scores:
	{ printf '%s\n' $(foreach s,$(SEEDS),$(foreach a,$(filter C%,$(ARMS)),$(a):$(s):0:all)); \
	  printf '%s\n' $(foreach s,$(SEEDS),$(foreach a,$(filter T%,$(ARMS)),$(a):$(s):$(if $(filter 1,$(s)),0,1):all)); } | grep . | \
	  xargs -P 12 -I{} sh -c 'x={}; a=$${x%%:*}; r=$${x#*:}; s=$${r%%:*}; r=$${r#*:}; $(MAKE) score ARM=$$a SEED=$$s TCARD=$${r%%:*} PART=$${r##*:}'

# the report's tables (scratch/tables153.md, every number also in tables153.json), the recount by other code, the looks
# (looks153.md: the CNN lives over their whole length, needs the first-half checkpoints in exp_00153/early/; the drift
# numbers), the readings made on the report reader's findings (after153.md), the report built from its text and
# tables, and the check that every number of the report's prose stands in a table
tables:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/tables153.py --json $(SC)/tables153.json > $(SC)/tables153.md
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/check153.py $(SC)/tables153.json > $(SC)/checks153.txt && cat $(SC)/checks153.txt
	cd $(DEV) && $(PY) $(SC)/looks153.py > $(SC)/looks153.md
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/after153.py > $(SC)/after153.md
	cd $(DEV) && $(PY) $(SC)/build153.py $(CURDIR)/README.md --source '$(SOURCE)'
	cd $(DEV) && $(PY) $(SC)/prose153.py $(CURDIR)/README.md

# the CNN lives' first-half checkpoints on the working exam, on the CPU (a look; for looks153.py)
early:
	cd $(DEV) && $(foreach l,CP_s1 CV_s1 CP_s2 CV_s2,CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 $(TORCH) $(SC)/exams153.py work $(l) --steps 5000 10000 15000 20000 25000 30000 --out $(OUT)/early &&) true

images:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/images153.py $(SC)/tables153.json $(CURDIR)/images

# the film: four stretches of a world no life has seen (spare seed 3001), every life's dream beside the world
video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && env $(G_T) OMP_NUM_THREADS=8 $(PY) $(SC)/video153.py -o $(OUT)/videos/variety_discs.mp4 --starts 4

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_renew.py tests/test_watch.py tests/test_wm_measures.py tests/test_dream_cnn.py -q
