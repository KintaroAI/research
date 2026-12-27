PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00021/001_credit
.PHONY: test run verify

test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_wall_symbols test_wall_credit

run:
	$(PYTHON) -B ../dev/wall_credit.py --out "$(OUT)"

verify:
	$(PYTHON) -B ../dev/verify_wall_credit.py "$(OUT)"
