PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00308/001_second
F307 ?= $(DATA)/exp_00307/001_descent
F290 ?= $(DATA)/exp_00290/001_neighbors
ARGS = "$(OUT)" "$(F307)" "$(F290)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test preflight run verify audit
test:
	$(PYTHON) -B ../dev/test_subword_second.py
preflight run verify:
	timeout 600 $(PYTHON) -Bu ../dev/subword_second.py $@ $(ARGS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	timeout 600 $(PYTHON) -B ../dev/audit308.py $(ARGS)
