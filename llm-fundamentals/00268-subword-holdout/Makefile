PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00268/001_holdout
F257 ?= $(DATA)/exp_00257/001_corpus
CACHE ?= /tmp/tinystories-f146
F235 ?= $(DATA)/exp_00235/001_deep
F242 ?= $(DATA)/exp_00242/001_transfer
export RAYON_NUM_THREADS := 16
export TOKENIZERS_PARALLELISM := true
export CUDA_VISIBLE_DEVICES :=
INPUTS = "$(OUT)" "$(F257)" "$(F235)" "$(F242)" "$(CACHE)"
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_holdout.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_holdout.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	$(PYTHON) -B ../dev/audit268.py $(INPUTS)
