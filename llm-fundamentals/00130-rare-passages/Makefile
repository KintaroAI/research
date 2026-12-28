PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00130/001_rare
OLD ?= $(ROOT)/exp_00123/001_notice
ABRUPT ?= $(ROOT)/exp_00125/001_rolling
GRADUAL ?= $(ROOT)/exp_00127/001_gradual
INPUTS = "$(OLD)" "$(ABRUPT)" "$(GRADUAL)"
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run verify compare
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_rare_passages
run: test
	$(PYTHON) -Bu ../dev/rare_passages.py $(INPUTS) "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_rare_passages.py $(INPUTS) "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/events.json" "$(REPEAT)/events.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
