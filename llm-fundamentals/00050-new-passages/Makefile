PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
JOINT ?= $(ROOT)/exp_00033
BASE ?= $(ROOT)/exp_00042
TREE ?= $(ROOT)/exp_00048
CAUTIOUS ?= $(ROOT)/exp_00049
OUT ?= $(ROOT)/exp_00050
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 4
export MKL_NUM_THREADS := 4
export OPENBLAS_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_new_passages test_cautious test_suffix_tree test_fresh_excerpts test_endings_in_context test_two_paths
run verify page:
	$(PYTHON) -B ../dev/new_passages.py $@ --joint "$(JOINT)" --base "$(BASE)" --tree "$(TREE)" --cautious "$(CAUTIOUS)" --out "$(OUT)"
