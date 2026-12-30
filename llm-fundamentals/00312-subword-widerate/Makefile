PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00312/001_widerate
F286 ?= $(DATA)/exp_00286/001_keyrate
F310 ?= $(DATA)/exp_00310/001_breadth
ARGS = "$(OUT)" "$(F286)" "$(F310)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 2
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: test preflight run verify audit
test:
	timeout 1200 $(PYTHON) -B ../dev/test_subword_widerate.py
preflight run verify:
	timeout 1200 $(PYTHON) -Bu ../dev/subword_widerate.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 1200 $(PYTHON) -B ../dev/audit312.py $(ARGS)
