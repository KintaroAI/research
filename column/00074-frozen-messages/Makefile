PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
OUT ?= $(ROOT)/exp_00074/001_messages
export CUDA_VISIBLE_DEVICES :=

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00072-six-from-start test
	cd ../dev && $(PYTHON) -B -m unittest -v test_frozen_messages
run: test
	$(PYTHON) -B ../dev/frozen_messages.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/check_frozen_messages.py "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
