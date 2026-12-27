PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00063
OUT ?= $(ROOT)/exp_00066
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_delayed_check test_longer_comparison test_all_phases test_transition_alarm
run verify page:
	$(PYTHON) -B ../dev/delayed_check.py $@ --base "$(BASE)" --out "$(OUT)"
