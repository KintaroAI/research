PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00080/001_local_readiness
OUT ?= $(ROOT)/exp_00084/001_relative_messages
export CUDA_VISIBLE_DEVICES :=

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00083-learning-from-anchors test
	cd ../dev && $(PYTHON) -B -m unittest -v test_relative_messages
run: test
	$(PYTHON) -B ../dev/relative_messages.py --base "$(BASE)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/check_relative_messages.py --base "$(BASE)" --out "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
