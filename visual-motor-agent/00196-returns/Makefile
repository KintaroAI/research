# Task 00210. Use one writer per run and one CPU worker per run and view.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00196
PREVIOUS ?= $(DATA)/exp_00193
MIXED ?= $(DATA)/exp_00170
DEST := $(abspath $(OUT))
IMAGES ?= $(DEST)/images
DEV := ../dev
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
PYTHON ?= ./venv/bin/python
CARD ?= 0
THREADS ?= 2
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$(THREADS) OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
ARMS := Return Feedback B100 B250 B500 B1000
SEEDS := 1 2
RUNS := $(foreach a,$(ARMS),$(addprefix $(a)_s,$(SEEDS)))
TAPES := $(foreach d,court discs,$(addprefix $(d)_s,$(SEEDS)))
LABEL = $(subst _, ,$@)
SEED = $(patsubst s%,%,$(word 2,$(LABEL)))
VIEWS := Live H1000 H2000 H3000 H4000 H7000
SCORES := $(foreach r,$(RUNS),$(addprefix score_$(r)_,$(if $(filter Feedback_%,$(r)),Live H3000,$(VIEWS))))
ARGS = --out "$(DEST)" --mixed "$(abspath $(MIXED))"
INPUTS = --out "$(DEST)" --previous "$(abspath $(PREVIOUS))"

.PHONY: tapes train parity $(TAPES) $(RUNS) score $(SCORES) tables check-tapes check-training check media test
tapes: $(TAPES)
$(TAPES):
	cd $(DEV) && $(CPU) cadence_tape.py --length 500000 --out "$(DEST)" --domain $(word 1,$(LABEL)) --seed $(SEED)

check-tapes:
	cd $(DEV) && $(CPU) returns_tapes.py $(INPUTS)
parity:
	cd $(DEV) && $(GPU) returns_train.py --parity

train:
	+$(MAKE) -j1 $(RUNS)
$(RUNS):
	@mkdir "$(DEST)/$@" || { echo 'Use a fresh run directory'; exit 1; }
	@cd $(DEV) && { $(GPU) returns_train.py --out "$(DEST)" --arm $(word 1,$(LABEL)) --seed $(SEED) \
	    > "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }

score: $(SCORES)
$(SCORES):
	@cd $(DEV) && { $(CPU) returns_eval.py $(ARGS) --arm $(word 2,$(LABEL)) --seed $(patsubst s%,%,$(word 3,$(LABEL))) \
	    --view $(word 4,$(LABEL)) $(if $(filter 1,$(FOLLOW)),--follow) > "$(DEST)/$@.log" 2>&1; \
	    rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }

tables:
	cd $(DEV) && $(CPU) returns_eval.py $(ARGS) --summary > "$(DEST)/tables.md.tmp" && mv "$(DEST)/tables.md.tmp" "$(DEST)/tables.md"

check-training:
	cd $(DEV) && $(CPU) returns_check.py $(INPUTS)
check: check-training
	cd $(DEV) && $(CPU) returns_recount.py $(ARGS)
media:
	cd $(DEV) && $(CPU) returns_media.py $(ARGS) --images "$(abspath $(IMAGES))"
test:
	cd $(DEV) && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cadence*.py tests/test_returns*.py
