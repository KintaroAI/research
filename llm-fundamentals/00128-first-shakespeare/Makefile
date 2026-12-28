PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(ROOT)/exp_00128/001_first
BASE ?= $(ROOT)/exp_00109/001_absence
PRIOR ?= $(ROOT)/exp_00125/001_rolling
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run verify compare page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_teach_residual test_rolling_loss test_verify_rolling_loss test_first_play
run: test
	$(PYTHON) -Bu ../dev/first_play.py "$(BASE)" "$(PRIOR)" "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/first_score.py "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_first_play.py "$(BASE)" "$(PRIOR)" "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/verify_first_play.py --compare "$(OUT)" "$(REPEAT)"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
