PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00026/001_duels
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_short_duels
run:
	$(PYTHON) -B ../dev/short_duels.py --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_short_duels.py "$(OUT)"
