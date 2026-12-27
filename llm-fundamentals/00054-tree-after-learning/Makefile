PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
TREE ?= $(ROOT)/exp_00048
CAUTIOUS ?= $(ROOT)/exp_00049
SOURCE ?= $(ROOT)/exp_00053
OUT ?= $(ROOT)/exp_00054
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 4
export MKL_NUM_THREADS := 4
export OPENBLAS_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_tree_after_learning test_cautious test_suffix_tree test_two_paths
run verify page:
	$(PYTHON) -B ../dev/tree_after_learning.py $@ --tree "$(TREE)" --cautious "$(CAUTIOUS)" --source "$(SOURCE)" --out "$(OUT)"
