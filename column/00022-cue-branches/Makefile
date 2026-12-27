PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00022/001_branches
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_cue_branches
run:
	$(PYTHON) -B ../dev/cue_branches.py --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_cue_branches.py "$(OUT)"
