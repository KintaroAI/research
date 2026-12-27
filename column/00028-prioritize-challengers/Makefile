PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00028/001_priority
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_prioritize_challengers
run:
	$(PYTHON) -B ../dev/prioritize_challengers.py --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_prioritize_challengers.py "$(OUT)"
