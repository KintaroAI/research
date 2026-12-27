PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00061
OUT ?= $(ROOT)/exp_00063
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_longer_comparison test_all_phases test_transition_alarm test_cold_start test_fresh_excerpts
run verify page:
	$(PYTHON) -B ../dev/longer_comparison.py $@ --base "$(BASE)" --out "$(OUT)"
