PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00060
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_transition_alarm test_cold_start test_fresh_excerpts
run verify page:
	$(PYTHON) -B ../dev/transition_alarm.py $@ --out "$(OUT)"
