PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00134/001_partial
PRIOR ?= $(ROOT)/exp_00132/001_first_gradual
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run verify page compare
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_teach_residual test_choose_style test_compact_split test_rare_passages test_twice_learn test_first_gradual test_partial_twice
run: test
	$(PYTHON) -Bu ../dev/partial_twice.py "$(PRIOR)" "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/partial_score.py "$(PRIOR)" "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_partial_twice.py "$(PRIOR)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_partial_twice.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
