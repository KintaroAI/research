PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00493/001_visible
override export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
INPUTS = "$(OUT)" "$(DATA)"
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_visible.py
preflight run verify:
	timeout 1350 $(PYTHON) -Bu ../dev/subword_visible.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 1350 $(PYTHON) -B ../dev/audit493.py $(INPUTS)
