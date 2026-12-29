PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
INPUT ?= $(ROOT)/exp_00141/001_reopen
OUT ?= $(ROOT)/exp_00142/001_reentry
export PYTHONPATH := $(abspath ../..)
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run verify page compare
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_reentry
run: test
	$(PYTHON) -Bu ../dev/reentry.py "$(INPUT)" "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_reentry.py "$(INPUT)" "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/reentry.py --page "$(OUT)"
compare:
	test -n "$(REPEAT)"
	$(PYTHON) -Bu ../dev/reentry.py --compare "$(OUT)" "$(REPEAT)"
