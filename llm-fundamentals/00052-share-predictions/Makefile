PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
JOINT ?= $(ROOT)/exp_00033
TREE ?= $(ROOT)/exp_00048
CAUTIOUS ?= $(ROOT)/exp_00049
SOURCE ?= $(ROOT)/exp_00050
OUT ?= $(ROOT)/exp_00052
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 4
export MKL_NUM_THREADS := 4
export OPENBLAS_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_share_predictions test_new_passages test_cautious test_suffix_tree test_two_paths
run verify page:
	$(PYTHON) -B ../dev/share_predictions.py $@ --joint "$(JOINT)" --tree "$(TREE)" --cautious "$(CAUTIOUS)" --source "$(SOURCE)" --out "$(OUT)"
