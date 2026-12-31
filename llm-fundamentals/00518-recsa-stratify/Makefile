PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00518/001_stratify
F517 ?= $(DATA)/exp_00517/001_permission
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
INPUTS = "$(OUT)" "$(F517)"
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_recsa_stratify.py
preflight run verify:
	$(PYTHON) -Bu ../dev/recsa_stratify.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	$(PYTHON) -B ../dev/audit518.py $(INPUTS)
