PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00030/001_full
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_first_conflict
run:
	$(PYTHON) -B ../dev/first_conflict.py --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_first_conflict.py "$(OUT)"
