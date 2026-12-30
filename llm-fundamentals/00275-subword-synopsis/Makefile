PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00275/001_synopsis
F257 ?= $(DATA)/exp_00257/001_corpus
CACHE ?= /tmp/tinystories-f146
F235 ?= $(DATA)/exp_00235/001_deep
F242 ?= $(DATA)/exp_00242/001_transfer
F268 ?= $(DATA)/exp_00268/001_holdout
export RAYON_NUM_THREADS := 12
export TOKENIZERS_PARALLELISM := true
export OPENBLAS_NUM_THREADS := 1
export CUDA_VISIBLE_DEVICES :=
INPUTS = "$(OUT)" "$(F257)" "$(F235)" "$(F242)" "$(F268)" "$(CACHE)"
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_synopsis.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_synopsis.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 1800 $(PYTHON) -B ../dev/audit275.py $(INPUTS)
