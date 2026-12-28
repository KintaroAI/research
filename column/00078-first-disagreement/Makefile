PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00076/001_held
OUT ?= $(ROOT)/exp_00078/001_switch
export CUDA_VISIBLE_DEVICES :=
ARGS = --base "$(BASE)" --out "$(OUT)"

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00076-held-messages test
	cd ../dev && $(PYTHON) -B -m unittest -v test_first_disagreement
run: test
	$(PYTHON) -B ../dev/first_disagreement.py $(ARGS)
verify:
	$(PYTHON) -B ../dev/check_first_disagreement.py $(ARGS)
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
