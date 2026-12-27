PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00040/001_boundaries
OUT ?= $(ROOT)/exp_00041/001_shifted
.PHONY: run test verify page
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_group_boundaries test_shifted_cuts
run: test
	$(PYTHON) -B ../dev/shifted_cuts.py --source "$(SOURCE)" --out "$(OUT)"
	$(MAKE) page
page:
	$(PYTHON) -B ../dev/shifted_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_shifted_cuts.py --source "$(SOURCE)" --out "$(OUT)"
