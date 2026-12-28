PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00086/001_shared_pairs
OUT ?= $(ROOT)/exp_00090/001_hidden_logic
export CUDA_VISIBLE_DEVICES :=

.PHONY: test run verify compare
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_shared_pairs test_hidden_logic
run: test
	$(PYTHON) -B ../dev/hidden_logic.py --base "$(BASE)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/check_hidden_logic.py --base "$(BASE)" --out "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
