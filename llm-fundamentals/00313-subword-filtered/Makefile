PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00313/001_filtered
F257 ?= $(DATA)/exp_00257/001_corpus
F268 ?= $(DATA)/exp_00268/001_holdout
F278 ?= $(DATA)/exp_00278/001_expanded
F281 ?= $(DATA)/exp_00281/001_matched
F309 ?= $(DATA)/exp_00309/001_categories
ARGS = "$(OUT)" "$(F257)" "$(F268)" "$(F278)" "$(F281)" "$(F309)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export RAYON_NUM_THREADS := 12
export TOKENIZERS_PARALLELISM := true
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_filtered.py
preflight run verify:
	timeout 2100 $(PYTHON) -Bu ../dev/subword_filtered.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 2100 $(PYTHON) -B ../dev/audit313.py $(ARGS)
