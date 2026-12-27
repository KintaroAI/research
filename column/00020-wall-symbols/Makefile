PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00020/001_symbols
.PHONY: test run verify

test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_wall_symbols

run:
	$(PYTHON) -B ../dev/wall_symbols.py --out "$(OUT)"

verify:
	$(PYTHON) -B ../dev/verify_wall_symbols.py "$(OUT)"
