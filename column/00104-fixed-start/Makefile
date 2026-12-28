PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
CONTROL ?= $(ROOT)/exp_00100/001_rule_return
OUT ?= $(ROOT)/exp_00104/001_fixed_start
export CUDA_VISIBLE_DEVICES :=

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00100-rule-return test
	cd ../dev && $(PYTHON) -B -m unittest -v test_fixed_start
run: test
	$(PYTHON) -B ../dev/fixed_start.py --control "$(CONTROL)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/check_fixed_start.py --control "$(CONTROL)" --out "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
