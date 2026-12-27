PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00023/001_find
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_find_cue
run:
	$(PYTHON) -B ../dev/find_cue.py --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_find_cue.py "$(OUT)"
