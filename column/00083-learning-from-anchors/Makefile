PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00083/001_learning_from_anchors
OUT ?= $(ROOT)/exp_00082/001_learning_from_anchors
export CUDA_VISIBLE_DEVICES :=

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00082-ambiguous-feedback test
	cd ../dev && $(PYTHON) -B -m unittest -v test_learning_from_anchors
run: test
	$(PYTHON) -B ../dev/learning_from_anchors.py --base "$(BASE)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/check_learning_from_anchors.py --base "$(BASE)" --out "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
