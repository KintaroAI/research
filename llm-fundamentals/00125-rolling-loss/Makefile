PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00125/001_rolling
PRIOR ?= $(ROOT)/exp_00123/001_notice
INPUTS = "$(PRIOR)"
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run verify compare page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_teach_residual test_rolling_loss test_verify_rolling_loss
run: test
	$(PYTHON) -Bu ../dev/rolling_loss.py $(INPUTS) "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/rolling_score.py "$(PRIOR)" "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_rolling_loss.py $(INPUTS) "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_rolling_loss.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
