PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
TREE ?= $(ROOT)/exp_00048
CAUTIOUS ?= $(ROOT)/exp_00049
LEARNERS ?= $(ROOT)/exp_00053
SOURCE ?= $(ROOT)/exp_00054
RANKING ?= $(ROOT)/exp_00057
OUT ?= $(ROOT)/exp_00059
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
export OPENBLAS_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_packed_branches test_branch_value test_prune_counts test_tree_after_learning test_cautious test_suffix_tree
run verify page:
	$(PYTHON) -B ../dev/packed_branches.py $@ --tree "$(TREE)" --cautious "$(CAUTIOUS)" --learners "$(LEARNERS)" --source "$(SOURCE)" --ranking "$(RANKING)" --out "$(OUT)"
