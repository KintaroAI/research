PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00033/001_tiles
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_frozen_tiles
run:
	$(PYTHON) -B ../dev/frozen_tiles.py --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_frozen_tiles.py "$(OUT)"
