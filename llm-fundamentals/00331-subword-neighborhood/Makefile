PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00331/001_neighborhood
ARGS = "$(OUT)" "$(DATA)"
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
export RAYON_NUM_THREADS := 10
export TOKENIZERS_PARALLELISM := true
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_neighborhood.py
preflight run verify:
	timeout 1200 $(PYTHON) -Bu ../dev/subword_neighborhood.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 1200 $(PYTHON) -Bu ../dev/audit331.py $(ARGS)
