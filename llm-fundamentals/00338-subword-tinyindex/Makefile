PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00338/001_tinyindex
ARGS = "$(OUT)" "$(DATA)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 4
export OMP_NUM_THREADS := 4
export MKL_NUM_THREADS := 4
export RAYON_NUM_THREADS := 4
export TOKENIZERS_PARALLELISM := true
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_tinyindex.py
preflight run verify:
	timeout 1800 $(PYTHON) -Bu ../dev/subword_tinyindex.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 1800 $(PYTHON) -Bu ../dev/audit338.py $(ARGS)
