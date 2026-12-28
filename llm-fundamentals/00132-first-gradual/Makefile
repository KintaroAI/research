PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00132/001_first_gradual
GRADUAL ?= $(ROOT)/exp_00127/001_gradual
NEW ?= $(ROOT)/exp_00128/001_first
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run page verify compare
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_teach_residual test_rolling_loss test_verify_rolling_loss test_first_play test_rare_passages test_twice_learn test_first_gradual
run: test
	$(PYTHON) -Bu ../dev/first_gradual.py "$(GRADUAL)" "$(NEW)" "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/first_gradual_score.py "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_first_gradual.py "$(GRADUAL)" "$(NEW)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_first_gradual.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
