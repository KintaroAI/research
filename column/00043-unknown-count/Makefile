PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00042/001_learned
OUT ?= $(ROOT)/exp_00043/001_count
.PHONY: run test verify page
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_group_boundaries test_learned_cuts test_unknown_count
run: test
	$(PYTHON) -B ../dev/unknown_count.py --source "$(SOURCE)" --out "$(OUT)"
	$(MAKE) page
page:
	$(PYTHON) -B ../dev/count_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_unknown_count.py --source "$(SOURCE)" --out "$(OUT)"
