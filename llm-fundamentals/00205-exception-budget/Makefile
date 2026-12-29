PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00205/001_budget
F178 ?= $(DATA)/exp_00178/001_replay
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
INPUTS = "$(OUT)" "$(F178)"
.PHONY: test preflight run verify
test:
	$(PYTHON) -B ../dev/test_exception_budget.py
preflight run verify:
	timeout 900 $(PYTHON) -Bu ../dev/exception_budget_study.py $@ $(INPUTS)
