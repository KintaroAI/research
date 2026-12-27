PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00035/001_balanced
BASE ?= $(HOME)/data/research/column/exp_00033/001_tiles/evidence.json
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_balanced_groups
run:
	$(PYTHON) -B ../dev/balanced_groups.py --base "$(BASE)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_balanced_groups.py --base "$(BASE)" --out "$(OUT)"
