PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00039/001_recursive
OUT ?= $(ROOT)/exp_00040/001_boundaries
.PHONY: run test verify page
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_group_boundaries
run: test
	$(PYTHON) -B ../dev/group_boundaries.py --source "$(SOURCE)" --out "$(OUT)"
	$(MAKE) page
page:
	$(PYTHON) -B ../dev/boundary_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_group_boundaries.py --source "$(SOURCE)" --out "$(OUT)"
	$(PYTHON) -B ../dev/boundary_credit.py "$(OUT)"
