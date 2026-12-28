PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00129/001_split
PRIOR ?= $(ROOT)/exp_00125/001_rolling
INPUTS = "$(PRIOR)"
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run verify compare page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_teach_residual test_choose_style test_compact_split
run: test
	$(PYTHON) -Bu ../dev/compact_split.py $(INPUTS) "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/compact_score.py "$(PRIOR)" "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_compact_split.py $(INPUTS) "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_compact_split.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
