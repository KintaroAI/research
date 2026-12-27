PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00041/001_shifted
OUT ?= $(ROOT)/exp_00042/001_learned
.PHONY: run test verify page
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_group_boundaries test_learned_cuts
run: test
	$(PYTHON) -B ../dev/learned_cuts.py --source "$(SOURCE)" --out "$(OUT)"
	$(MAKE) page
page:
	$(PYTHON) -B ../dev/learned_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_learned_cuts.py --source "$(SOURCE)" --out "$(OUT)"
