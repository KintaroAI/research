PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/column
OUT ?= $(ROOT)/exp_00057/001_frequency
CONTROL ?= $(ROOT)/exp_00055/001_exploration
.PHONY: run test verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_practice_frequency
run: test
	$(PYTHON) -B ../dev/practice_frequency.py --control "$(CONTROL)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_practice_frequency.py --control "$(CONTROL)" --out "$(OUT)"
