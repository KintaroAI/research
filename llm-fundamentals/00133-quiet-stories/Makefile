PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00133/001_quiet
PRIOR ?= $(ROOT)/exp_00128/001_first
WORKERS ?= 24
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run page verify compare
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_teach_residual test_rare_passages test_twice_learn test_quiet_stories
run: test
	$(PYTHON) -Bu ../dev/quiet_stories.py "$(PRIOR)" "$(OUT)" "$(WORKERS)"
page:
	$(PYTHON) -Bu ../dev/quiet_score.py "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_quiet.py "$(PRIOR)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_quiet.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
