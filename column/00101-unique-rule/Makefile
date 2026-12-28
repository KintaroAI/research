PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00093/001_ready_pairs
OUT ?= $(ROOT)/exp_00101/001_unique_rule
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00093-ready-pairs test
	cd ../dev && $(PYTHON) -B -m unittest -v test_unique_rule
run: test
	$(PYTHON) -Bu ../dev/unique_rule.py --base "$(BASE)" --out "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/check_unique_rule.py --base "$(BASE)" --out "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
