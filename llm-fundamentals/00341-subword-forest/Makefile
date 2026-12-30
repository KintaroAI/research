PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00341/001_forest
ARGS = "$(OUT)" "$(DATA)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export RAYON_NUM_THREADS := 1
export TOKENIZERS_PARALLELISM := true
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_forest.py
preflight run verify:
	timeout 2400 $(PYTHON) -Bu ../dev/subword_forest.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 2400 $(PYTHON) -Bu ../dev/audit341.py $(ARGS)
