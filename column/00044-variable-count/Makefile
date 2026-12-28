PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00043/001_count
OUT ?= $(ROOT)/exp_00044/001_variable
.PHONY: run test verify page
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_group_boundaries test_learned_cuts test_unknown_count test_variable_count
run: test
	$(PYTHON) -B ../dev/variable_count.py --source "$(SOURCE)" --out "$(OUT)"
	$(MAKE) page
page:
	$(PYTHON) -B ../dev/variable_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_variable_count.py --source "$(SOURCE)" --out "$(OUT)"
