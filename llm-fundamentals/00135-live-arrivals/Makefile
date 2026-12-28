PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00135/001_arrivals
PRIOR ?= $(ROOT)/exp_00128/001_first
PAIRS ?= $(ROOT)/exp_00133/001_quiet
WORKERS ?= 36
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run page verify compare
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_teach_residual test_rare_passages test_twice_learn test_live_arrivals
run: test
	$(PYTHON) -Bu ../dev/live_arrivals.py "$(PRIOR)" "$(PAIRS)" "$(OUT)" "$(WORKERS)"
page:
	$(PYTHON) -Bu ../dev/arrivals_score.py "$(PAIRS)" "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_arrivals.py "$(PRIOR)" "$(PAIRS)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_arrivals.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
