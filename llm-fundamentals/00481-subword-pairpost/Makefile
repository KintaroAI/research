PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00481/001_pairpost
F257 ?= $(DATA)/exp_00257/001_corpus
F471 ?= $(DATA)/exp_00471/001_tags
F479 ?= $(DATA)/exp_00479/001_budgetpost
override export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
INPUTS = "$(OUT)" "$(F257)" "$(F471)" "$(F479)"
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_pairpost.py
preflight run verify:
	timeout 3600 $(PYTHON) -Bu ../dev/subword_pairpost.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 3600 $(PYTHON) -B ../dev/audit481.py $(INPUTS)
