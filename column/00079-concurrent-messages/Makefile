PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00074/001_messages
OUT ?= $(ROOT)/exp_00079/001_concurrent_messages
export CUDA_VISIBLE_DEVICES :=

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00072-six-from-start test
	cd ../dev && $(PYTHON) -B -m unittest -v test_frozen_messages test_concurrent_messages
run: test
	$(PYTHON) -B ../dev/concurrent_messages.py --base "$(BASE)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/check_concurrent_messages.py --base "$(BASE)" --out "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
