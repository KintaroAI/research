PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00490/001_lateaccess
override export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
INPUTS = "$(OUT)" "$(DATA)"
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_lateaccess.py
preflight run verify:
	timeout 1200 $(PYTHON) -Bu ../dev/subword_lateaccess.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 1200 $(PYTHON) -B ../dev/audit490.py $(INPUTS)
