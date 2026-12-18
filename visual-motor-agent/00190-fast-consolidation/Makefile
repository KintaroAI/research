# Task 00204. The two seed jobs share one card under make -j2 train.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00190
PREVIOUS ?= $(DATA)/exp_00187
MIXED ?= $(DATA)/exp_00170
DEST := $(abspath $(OUT))
IMAGES ?= $(DEST)/images
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
PYTHON ?= ./venv/bin/python
CARD ?= 0
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
DEV := ../dev
ORDERS := Court Discs
ARMS := Ordinary Decay Constant
SEEDS := 1 2
RUNS := $(foreach d,$(ORDERS),$(foreach a,$(ARMS),$(addprefix $(d)_$(a)_s,$(SEEDS))))
SCORES := $(foreach d,$(ORDERS),$(foreach a,Ordinary Before Decay Constant Slow,$(addprefix score_$(d)_$(a)_s,$(SEEDS))))
LABEL = $(subst _, ,$(patsubst score_%,%,$@))
FLAGS = --out "$(DEST)" --first $(word 1,$(LABEL)) --arm $(word 2,$(LABEL)) --seed $(patsubst s%,%,$(word 3,$(LABEL)))
ARGS = --out "$(DEST)" --mixed "$(abspath $(MIXED))"

.PHONY: train score $(RUNS) $(SCORES) check check-training tables media test
train: $(RUNS)
score: $(SCORES)

$(RUNS):
	@mkdir -p "$(DEST)"
	@mkdir "$(DEST)/$@" || { echo 'Use a fresh output directory'; exit 1; }
	@cd $(DEV) && { $(GPU) consolidation.py $(FLAGS) --previous "$(abspath $(PREVIOUS))" \
		> "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }

$(SCORES):
	@cd $(DEV) && { $(CPU) consolidation_eval.py $(FLAGS) --mixed "$(abspath $(MIXED))" \
		$(if $(filter 1,$(FOLLOW)),--follow) > "$(DEST)/$@.log" 2>&1; \
		rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }

tables:
	cd $(DEV) && $(CPU) consolidation_eval.py $(ARGS) --summary > "$(DEST)/tables.md.tmp" \
		&& mv "$(DEST)/tables.md.tmp" "$(DEST)/tables.md"

check-training:
	cd $(DEV) && $(CPU) consolidation_training_check.py --out "$(DEST)" --previous "$(abspath $(PREVIOUS))"

check: check-training
	cd $(DEV) && $(CPU) consolidation_check.py $(ARGS)

media:
	cd $(DEV) && $(CPU) consolidation_media.py $(ARGS) --images "$(abspath $(IMAGES))"

test:
	cd $(DEV) && $(CPU) -m pytest -q -p no:cacheprovider tests/test_consolidation*.py tests/test_rehearsal*.py
