PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00029/001_reserve
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_error_reserve
run:
	$(PYTHON) -B ../dev/error_reserve.py --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_error_reserve.py "$(OUT)"
