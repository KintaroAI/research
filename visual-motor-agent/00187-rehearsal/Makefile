# Task 00201. The name of each branch gives the first world and replay percentage.
ARMS := Court Court0 Court1 Court5 Court10 Discs Discs0 Discs1 Discs5 Discs10
SCORED := $(ARMS)
FIRST = $(if $(filter Court%,$(ARM)),Court,Discs)
EXTRA :=
DEV := ../dev
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00187
DEST = $(abspath $(OUT))
MIXED ?= $(DATA)/exp_00170
IMAGES ?= $(DEST)/images
RUNS := $(foreach seed,1 2,$(addsuffix _s$(seed),$(ARMS)))
JOBS := $(addprefix score_,$(foreach seed,1 2,$(addsuffix _s$(seed),$(SCORED))))
SEED = $(lastword $(subst _s, ,$@))
ARM = $(firstword $(subst _s, ,$(patsubst score_%,%,$@)))
CARD = $(if $(filter 1,$(SEED)),0,1)
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) OMP_NUM_THREADS=8 $(TORCH) -Bu
PYTHON ?= ./venv/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
ARGS = rehearsal --out "$(DEST)" --mixed "$(abspath $(MIXED))" $(EXTRA)

.PHONY: train train_s1 train_s2 $(RUNS) status test
train: train_s1 train_s2
train_s1 train_s2:
	@set -e; for arm in $(ARMS); do $(MAKE) "$${arm}_s$(SEED)"; done

$(RUNS):
	@if test "$(ARM)" != "$(FIRST)"; then \
		test "$$(cat "$(DEST)/$(FIRST)_s$(SEED).status")" = 0 || { echo "Train $(FIRST)_s$(SEED) first"; exit 1; }; fi
	@mkdir -p "$(DEST)"
	@mkdir "$(DEST)/$@" || { echo "Use a fresh run directory"; exit 1; }
	@cd $(DEV) && { $(GPU) rehearsal.py --arm "$(ARM)" --seed $(SEED) --out "$(DEST)" \
		> "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }

status:
	@for run in $(RUNS); do \
		if test -f "$(DEST)/$$run.log"; then echo "$$run"; tail -n 1 "$(DEST)/$$run.log"; fi; \
		if test -s "$(DEST)/$$run.status"; then echo "exit $$(cat "$(DEST)/$$run.status")"; fi; done

.PHONY: score score_s1 score_s2 $(JOBS) tables check media
score: score_s1 score_s2
score_s1 score_s2:
	@set -e; for arm in $(SCORED); do $(MAKE) "score_$${arm}_s$(SEED)"; done

$(JOBS):
	@mkdir -p "$(DEST)"
	@cd $(DEV) && { $(CPU) rehearsal_eval.py $(ARGS) --arm "$(ARM)" --seed $(SEED) \
		$(if $(filter 1,$(FOLLOW)),--follow) > "$(DEST)/$@.log" 2>&1; \
		rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }

tables:
	cd $(DEV) && $(CPU) rehearsal_eval.py $(ARGS) --summary > "$(DEST)/tables.md.tmp" \
		&& mv "$(DEST)/tables.md.tmp" "$(DEST)/tables.md"

check:
	cd $(DEV) && $(CPU) rehearsal_check.py $(ARGS)

media:
	cd $(DEV) && $(CPU) rehearsal_media.py $(ARGS) --images "$(abspath $(IMAGES))"

test:
	cd $(DEV) && $(CPU) -m pytest -q -p no:cacheprovider tests/test_rehearsal*.py tests/test_worlds*.py
