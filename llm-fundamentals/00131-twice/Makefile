PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00131/001_twice
OLD ?= $(ROOT)/exp_00123/001_notice
ABRUPT ?= $(ROOT)/exp_00125/001_rolling
GRADUAL ?= $(ROOT)/exp_00127/001_gradual
NEW ?= $(ROOT)/exp_00128/001_first
TIMING ?= $(ROOT)/exp_00130/001_rare
INPUTS = "$(OLD)" "$(ABRUPT)" "$(GRADUAL)" "$(NEW)" "$(TIMING)" "$(OUT)"
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run page verify compare
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_teach_residual test_rare_passages test_twice_learn
run: test
	$(PYTHON) -Bu ../dev/twice_learn.py "$(ABRUPT)" "$(GRADUAL)" "$(NEW)" "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/twice_score.py $(INPUTS)
verify:
	$(PYTHON) -Bu ../dev/verify_twice.py $(INPUTS)
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_twice.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
