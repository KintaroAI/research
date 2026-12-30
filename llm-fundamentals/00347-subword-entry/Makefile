PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00347/001_entry
ARGS = "$(OUT)" "$(DATA)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export RAYON_NUM_THREADS := 1
export TOKENIZERS_PARALLELISM := true
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_entry.py
preflight run verify:
	timeout 2400 $(PYTHON) -Bu ../dev/subword_entry.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 2400 $(PYTHON) -Bu ../dev/audit347.py $(ARGS)
