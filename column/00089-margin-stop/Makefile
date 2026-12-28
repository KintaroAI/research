PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00080/001_local_readiness
PRIOR ?= $(ROOT)/exp_00087/001_agreeing_readers
OUT ?= $(ROOT)/exp_00089/001_margin_stop
export CUDA_VISIBLE_DEVICES :=

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00087-agreeing-readers test
	cd ../dev && $(PYTHON) -B -m unittest -v test_margin_stop
run: test
	$(PYTHON) -B ../dev/margin_stop.py --base "$(BASE)" --prior "$(PRIOR)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/check_margin_stop.py --base "$(BASE)" --prior "$(PRIOR)" --out "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
