PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00229/001_forest
F178 ?= $(DATA)/exp_00178/001_replay
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test preflight run verify
test:
	nice -n 10 $(PYTHON) -B ../dev/test_forest_replay.py
preflight run verify:
	timeout 600 nice -n 10 $(PYTHON) -Bu ../dev/forest_replay.py $@ "$(OUT)" "$(F178)"
