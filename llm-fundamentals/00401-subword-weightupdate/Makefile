PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00401/001_weightupdate
ARGS = "$(OUT)" "$(DATA)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 2
export OMP_NUM_THREADS := 2
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_weightupdate.py
preflight run verify:
	timeout 900 $(PYTHON) -Bu ../dev/subword_weightupdate.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 900 $(PYTHON) -Bu ../dev/audit401.py $(ARGS)
