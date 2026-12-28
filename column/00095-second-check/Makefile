PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00080/001_local_readiness
PRIOR ?= $(ROOT)/exp_00092/001_ranked_stop
OUT ?= $(ROOT)/exp_00095/001_second_check
export CUDA_VISIBLE_DEVICES :=

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00092-ranked-stop test
	cd ../dev && $(PYTHON) -B -m unittest -v test_second_check
run: test
	$(PYTHON) -B ../dev/second_check.py --base "$(BASE)" --prior "$(PRIOR)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/check_second_check.py --base "$(BASE)" --prior "$(PRIOR)" --out "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
