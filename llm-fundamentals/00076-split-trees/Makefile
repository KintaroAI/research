PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
POOL ?= $(ROOT)/exp_00059
TESTS ?= $(ROOT)/exp_00070
ALARM ?= $(ROOT)/exp_00071
OUT ?= $(ROOT)/exp_00076
.PHONY: test run verify audit page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_split_trees test_packed_branches test_identical_endings test_persistent_change
run verify audit page:
	OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 $(PYTHON) -B ../dev/split_trees.py $@ --pool "$(POOL)" --tests "$(TESTS)" --alarm "$(ALARM)" --out "$(OUT)"
