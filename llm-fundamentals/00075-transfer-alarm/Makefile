PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00071
STORIES ?= $(ROOT)/exp_00068
OUT ?= $(ROOT)/exp_00075
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_transfer_alarm test_persistent_change test_broad_change test_transition_alarm
run verify page:
	$(PYTHON) -B ../dev/transfer_alarm.py $@ --base "$(BASE)" --stories "$(STORIES)" --out "$(OUT)"
