PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00306/001_symbols
F286 ?= $(DATA)/exp_00286/001_keyrate
F290 ?= $(DATA)/exp_00290/001_neighbors
ARGS = "$(OUT)" "$(F286)" "$(F290)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_symbols.py
preflight run verify:
	timeout 600 $(PYTHON) -Bu ../dev/subword_symbols.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 600 $(PYTHON) -B ../dev/audit306.py $(ARGS)
