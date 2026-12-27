PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00031/001_supported
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_repeated_patches
run:
	$(PYTHON) -B ../dev/repeated_patches.py --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_repeated_patches.py "$(OUT)"
