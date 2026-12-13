# Makefile for experiment vm-00152-carried-state
#
# Task 00165 (the owner, 2026-12-12, to my proposal after two documents on a shared recurrent context: "proceed with one
# experiment you suggested to do"; ARCHITECTURE.md section 16, stage A). dev/state_net.py: vm-00151's X net with its shared
# layer carried from tick to tick. It is given the frame only (with a band of columns hidden at times, and told which
# pixels are hidden) and paints the whole next frame and the next movement image. dev/twins.py: matched pairs of
# stretches that show the same frame at a tick T and differ before and after in one disc, which is then hidden in both.
#   S   the carried state                                        --frames 1 --carry 1
#   W   a window of 8 frames and no state                        --frames 8 --carry 0
#   F   one frame and no state (the zero)                        --frames 1 --carry 0
#   N   the carried state, a life without hidings                --frames 1 --carry 1 --hide 0
# A life's name: its arm, the world's letter (D, the discs) and its seed (SD_s1). 60k ticks, a checkpoint every 5k ticks,
# seeds 1 and 2, one run each: 8 lives. Two cards (CARD: 0 the RTX 3090, 1 the RTX 4090; S, W and F on the RTX 4090, N
# on the RTX 3090: in the pilot the RTX 4090 ran two lives at about 30 ticks a second each and the RTX 3090 at about 12).
# The lives need a CUDA PyTorch: TORCH (~/venvs/vm-gpu/bin/python). Outputs go to
# ~/data/research/visual-motor-agent/exp_00152/.
#
# Usage:
#   make pilot                                  — every arm for 3,000 ticks (exp_00152/pilot/)
#   make life ARM=SD [SEED=1]                   — one life
#   make lives [SEED=1] [ARMS="..."]            — the four lives of a seed at once (and again with SEED=2)
#   make twins ARMS="SD" [SEED=1] [STEPS=...]   — the matched pairs on the working exam at the six checkpoints of the
#                                                 second half, with the controls (a score at hand is kept)
#   make spares [SEED=1]                        — at 60,000 ticks: the pairs of three exams of other discs (3001 to 3003)
#   make dream ARMS="SD" [SEED=1]               — the standard exam's dream at the six checkpoints: the painted frame fed
#                                                 back, and (the arms with a carried state) in the state alone
#   make scores [SJOBS=4] [SEED=1]              — twins, spares and dream for every life of a seed, SJOBS at once
#   make looks                                  — from the pairs' arrays: the sample, S beside W pair by pair, the split
#                                                 by disc size; and the look at the state's age (a card)
#   make after [SEED=1]                         — the readings added after the report's independent reading, at the six
#                                                 checkpoints: S and W read again with the centre rule (S on four
#                                                 exams); every arm given its own paintings under the hiding; S given
#                                                 only the last 4 and 2 whole frames; longer hidings (pairs good for 33
#                                                 ticks after T, the whole input hidden, four exams): S, S fed, W fed
#   make replay                                 — the last weights, frozen, on each life's own world after its end (a card)
#   make tables                                 — the report's tables (scratch/tables152.txt), the recount from the
#                                                 arrays, and the report built from its text and tables
#   make images ; make video                    — the report's pictures; the films in exp_00152/videos/ (seed 1 and seed 2)
#   make test                                   — tests/test_twins.py and tests/test_state_net.py (no GPU)

DEV = ../dev
PY = ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
D = $(HOME)/data/research/visual-motor-agent
OUT = $(D)/exp_00152
KINDS = S W F N
ARM ?= SD
ARMS ?= $(foreach k,$(KINDS),$(k)D)
SEED ?= 1
TICKS ?= 60000
SJOBS ?= 4
BASE = --save_every 5000 --compiled reduce-overhead
set_S = --frames 1 --carry 1
set_W = --frames 8 --carry 0
set_F = --frames 1 --carry 0
set_N = --frames 1 --carry 1 --hide 0
card_S = 1
card_W = 1
card_F = 1
card_N = 0
kind = $(patsubst %D,%,$(1))
set = $(set_$(call kind,$(1)))
card = $(or $(CARD),$(card_$(call kind,$(1))))
G = CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(call card,$(1))
T = $(call G,$(1)) OMP_NUM_THREADS=4 $(TORCH) state_net.py
HALF = 35000 40000 45000 50000 55000 60000
SPARES = 3001 3002 3003
STATE = SD ND
pad = $$(printf %08d $(1))
SC = $(OUT)/scratch
# the report's builder: the paragraph on the report's independent reading, and the report's source line
SOURCE = `exp/vm-00152` (code: `visual-motor-agent/dev/`; the lives ran `dev/state_net.py` as kept in `exp_00152/src/state_net_lives.py`; a short life of every arm ends with the same weights to the last bit under both files, and only the scoring was changed after, sections 4 and 9)
BUILD ?= --review $(SC)/review152.txt --tests $(SC)/tests152.txt --source '$(SOURCE)'
GT = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(or $(CARD),1) OMP_NUM_THREADS=8 $(TORCH)

LONG = --after 33 --ticks 8 16 24 32 --modes all
# one reading of the pairs kept under a name of its own: arm, checkpoint, the file's name, the options
more = { [ -e $(OUT)/$(1)_s$(SEED)/wm/step_$(call pad,$(2))_twins_$(3).json ] || env $(call T,$(1)) twins $(OUT)/$(1)_s$(SEED) --step $(2) $(4) >> $(OUT)/$(1)_s$(SEED).wm.log 2>&1; } &&

.PHONY: pilot lives life twins spares dream scores score1 looks after replay tables images video test

pilot:
	mkdir -p $(OUT)/pilot
	printf '%s\n' $(ARMS) | xargs -P 4 -I{} $(MAKE) life ARM={} TICKS=3000 OUT=$(OUT)/pilot BASE="--save_every 1000 --compiled reduce-overhead"

lives:
	printf '%s\n' $(ARMS) | xargs -P 4 -I{} $(MAKE) life ARM={}

life:
	mkdir -p $(OUT)
	cd $(DEV) && { [ -e $(OUT)/$(ARM)_s$(SEED)/ckpt_final.pt ] || env $(call T,$(ARM)) life --config configs/W1_discs.json --seed $(SEED) --steps $(TICKS) $(BASE) $(call set,$(ARM)) -o $(OUT)/$(ARM)_s$(SEED) > $(OUT)/$(ARM)_s$(SEED).log 2>&1; }

twins:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(or $(STEPS),$(HALF)),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$(call pad,$(s))_twins_work.json ] || env $(call T,$(a)) twins $(OUT)/$(a)_s$(SEED) --step $(s) --controls >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true

spares:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach x,$(SPARES),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$(call pad,$(TICKS))_twins_exam$(x).json ] || env $(call T,$(a)) twins $(OUT)/$(a)_s$(SEED) --step $(TICKS) --exam-seed $(x) --controls >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&)) true

dream:
	cd $(DEV) && $(foreach a,$(ARMS),$(foreach s,$(or $(STEPS),$(HALF)),\
	  { [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$(call pad,$(s))_pair_work.json ] || env $(call T,$(a)) dream $(OUT)/$(a)_s$(SEED) --step $(s) >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } && \
	  $(if $(filter $(a),$(STATE)),{ [ -e $(OUT)/$(a)_s$(SEED)/wm/step_$(call pad,$(s))_pair_work_state.json ] || env $(call T,$(a)) dream $(OUT)/$(a)_s$(SEED) --step $(s) --how state >> $(OUT)/$(a)_s$(SEED).wm.log 2>&1; } &&,))) true

score1:
	$(MAKE) twins ARMS=$(ARM) && $(MAKE) spares ARMS=$(ARM) && $(MAKE) dream ARMS=$(ARM)

scores:
	printf '%s\n' $(ARMS) | xargs -P $(SJOBS) -I{} $(MAKE) score1 ARM={}

looks:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -W ignore $(SC)/looks152.py > $(SC)/looks152.txt
	cd $(DEV) && $(GT) $(SC)/age152.py > $(SC)/age152.txt

after:
	cd $(DEV) && $(foreach s,$(or $(STEPS),$(HALF)),\
	  $(foreach a,SD WD FD,$(call more,$(a),$(s),work_centre,--name work_centre)) \
	  $(foreach x,$(SPARES),$(call more,SD,$(s),exam$(x)_centre,--exam-seed $(x) --name exam$(x)_centre)) \
	  $(foreach a,SD WD FD ND,$(call more,$(a),$(s),work_fed,--feed)) \
	  $(call more,SD,$(s),work_g4,--given 4) $(call more,SD,$(s),work_g2,--given 2) \
	  $(call more,SD,$(s),work_long,$(LONG)) $(call more,SD,$(s),work_fed_long,$(LONG) --feed) $(call more,WD,$(s),work_fed_long,$(LONG) --feed) \
	  $(foreach x,$(SPARES),$(call more,SD,$(s),exam$(x)_long,--exam-seed $(x) $(LONG)) $(call more,SD,$(s),exam$(x)_fed_long,--exam-seed $(x) $(LONG) --feed) \
	    $(call more,WD,$(s),exam$(x)_fed_long,--exam-seed $(x) $(LONG) --feed))) true

replay:
	cd $(DEV) && $(GT) $(SC)/after152.py replay

tables:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/tables152.py > $(SC)/tables152.txt
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -W ignore $(SC)/after152.py tables > $(SC)/after152.txt
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/check152.py $(SC)/tables152.txt > $(SC)/checks152.txt && cat $(SC)/checks152.txt
	cd $(DEV) && $(PY) $(SC)/build152.py $(CURDIR)/README.md $(BUILD)
	cd $(DEV) && $(PY) $(SC)/prose152.py $(CURDIR)/README.md

images:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) $(SC)/images152.py $(CURDIR)/images

video:
	mkdir -p $(OUT)/videos
	cd $(DEV) && OMP_NUM_THREADS=8 $(PY) $(SC)/video152.py -o $(OUT)/videos/hidden_disc.mp4
	cd $(DEV) && OMP_NUM_THREADS=8 $(PY) $(SC)/video152.py -o $(OUT)/videos/hidden_disc_s2.mp4 --seed 2

test:
	cd $(DEV) && OMP_NUM_THREADS=16 $(PY) -m pytest tests/test_twins.py tests/test_state_net.py -q
