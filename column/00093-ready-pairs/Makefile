PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00090/001_hidden_logic
OUT ?= $(ROOT)/exp_00093/001_ready_pairs
export CUDA_VISIBLE_DEVICES :=

.PHONY: test run verify compare
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_shared_pairs test_hidden_logic test_ready_pairs
run: test
	$(PYTHON) -Bu ../dev/ready_pairs.py --base "$(BASE)" --out "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/check_ready_pairs.py --base "$(BASE)" --out "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
