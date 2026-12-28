PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00080/001_local_readiness
PRIOR ?= $(ROOT)/exp_00085/001_transition_votes
OUT ?= $(ROOT)/exp_00087/001_agreeing_readers
export CUDA_VISIBLE_DEVICES :=

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00085-transition-votes test
	cd ../dev && $(PYTHON) -B -m unittest -v test_agreeing_readers
run: test
	$(PYTHON) -B ../dev/agreeing_readers.py --base "$(BASE)" --prior "$(PRIOR)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/check_agreeing_readers.py --base "$(BASE)" --prior "$(PRIOR)" --out "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
