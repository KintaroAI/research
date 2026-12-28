PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00109/001_absence
FIXED ?= $(ROOT)/exp_00102
OUT ?= $(ROOT)/exp_00110
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run verify page compare
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_one_challenger
run:
	$(PYTHON) -Bu ../dev/one_challenger.py "$(BASE)" "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_challenger.py "$(FIXED)" "$(BASE)" "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/challenger_page.py "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/choices.npz" "$(REPEAT)/choices.npz"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
