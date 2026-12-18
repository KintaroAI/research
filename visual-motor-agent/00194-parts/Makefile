# Task 00208. All inference runs on CPU, with the eight published open recordings.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00194
PREVIOUS ?= $(DATA)/exp_00190
MIXED ?= $(DATA)/exp_00170
DEST := $(abspath $(OUT))
IMAGES ?= $(DEST)/images
PYTHON ?= ./venv/bin/python
DEV := ../dev
THREADS ?= 4
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$(THREADS) OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
ARGS = --out "$(DEST)" --previous "$(abspath $(PREVIOUS))" --mixed "$(abspath $(MIXED))"
MASKS := FUU UFU UUF FFU FUF UFF
JOBS := $(foreach m,$(MASKS),$(foreach o,Court Discs,$(addprefix $(o)_$(m)_s,1 2)))
LABEL = $(subst _, ,$@)

.PHONY: score tables media test check $(JOBS)
score: $(JOBS)
$(JOBS):
	@mkdir -p "$(DEST)"
	@cd $(DEV) && { $(CPU) parts.py $(ARGS) --first $(word 1,$(LABEL)) --mask $(word 2,$(LABEL)) --seed $(patsubst s%,%,$(word 3,$(LABEL))) \
	   > "$(DEST)/$@.log" 2>&1; rc=$$?; echo $$rc > "$(DEST)/$@.status"; exit $$rc; }

tables:
	cd $(DEV) && $(CPU) parts_tables.py $(ARGS) > "$(DEST)/tables.md.tmp" && mv "$(DEST)/tables.md.tmp" "$(DEST)/tables.md"

media:
	cd $(DEV) && $(CPU) parts_media.py $(ARGS) --images "$(abspath $(IMAGES))"

check:
	cd $(DEV) && $(CPU) parts_check.py $(ARGS)

test:
	cd $(DEV) && $(CPU) -m pytest -q -p no:cacheprovider tests/test_parts*.py
