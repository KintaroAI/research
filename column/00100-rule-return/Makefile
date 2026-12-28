PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00080/001_local_readiness
PRIOR ?= $(ROOT)/exp_00095/001_second_check
START ?= $(ROOT)/exp_00098/001_reopen_practice
OUT ?= $(ROOT)/exp_00100/001_rule_return
export CUDA_VISIBLE_DEVICES :=

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00098-reopen-practice test
	cd ../dev && $(PYTHON) -B -m unittest -v test_rule_return
run: test
	$(PYTHON) -B ../dev/rule_return.py --base "$(BASE)" --prior "$(PRIOR)" --start "$(START)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/check_rule_return.py --base "$(BASE)" --prior "$(PRIOR)" --start "$(START)" --out "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
