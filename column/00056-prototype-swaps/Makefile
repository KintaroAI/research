PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/column
OUT ?= $(ROOT)/exp_00056/001_swaps
CONTROL ?= $(ROOT)/exp_00055/001_exploration
.PHONY: run test verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_prototype_swaps
run: test
	$(PYTHON) -B ../dev/prototype_swaps.py --control "$(CONTROL)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_prototype_swaps.py --control "$(CONTROL)" --out "$(OUT)"
