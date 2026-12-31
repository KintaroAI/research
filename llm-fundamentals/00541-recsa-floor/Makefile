PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00541/001_floor
F534 ?= $(DATA)/exp_00534/001_words
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
INPUTS = "$(OUT)" "$(F534)"
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_recsa_floor.py
preflight run verify:
	$(PYTHON) -Bu ../dev/recsa_floor.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	$(PYTHON) -B ../dev/audit541_precision.py $(INPUTS)
