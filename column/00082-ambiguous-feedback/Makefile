PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00080/001_local_readiness
PRIOR ?= $(ROOT)/exp_00081/003_reader_feedback
OUT ?= $(ROOT)/exp_00082/001_ambiguous_feedback
export CUDA_VISIBLE_DEVICES :=

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00081-reader-feedback test
	cd ../dev && $(PYTHON) -B -m unittest -v test_ambiguous_feedback
run: test
	$(PYTHON) -B ../dev/ambiguous_feedback.py --base "$(BASE)" --prior "$(PRIOR)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/check_ambiguous_feedback.py --base "$(BASE)" --prior "$(PRIOR)" --out "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
