PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00328/001_fresh
ARGS = "$(OUT)" "$(DATA)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 2
export OMP_NUM_THREADS := 2
export RAYON_NUM_THREADS := 10
export TOKENIZERS_PARALLELISM := true
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_fresh.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_fresh.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 1800 $(PYTHON) -Bu ../dev/audit328.py $(ARGS)
