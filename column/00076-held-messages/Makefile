PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00074/001_messages
OUT ?= $(ROOT)/exp_00076/001_held
export CUDA_VISIBLE_DEVICES :=
ARGS = --base "$(BASE)" --out "$(OUT)"

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00074-frozen-messages test
	cd ../dev && $(PYTHON) -B -m unittest -v test_held_messages
run: test
	$(PYTHON) -B ../dev/held_messages.py $(ARGS)
verify:
	$(PYTHON) -B ../dev/check_held_messages.py $(ARGS)
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
