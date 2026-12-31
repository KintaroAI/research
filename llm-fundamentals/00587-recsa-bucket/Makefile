PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00587/001_bucket
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(DATA)"
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_recsa_bucket.py
preflight run verify:
	timeout 450 $(PYTHON) -Bu ../dev/recsa_bucket.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	$(PYTHON) -B ../dev/audit587.py $(INPUTS)
