PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00036/001_discovery
OUT ?= $(ROOT)/exp_00037/001_uneven
.PHONY: run test verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_discover_groups test_uneven_exploration
run: test
	$(PYTHON) -B ../dev/uneven_exploration.py --source "$(SOURCE)" --out "$(OUT)"
	$(PYTHON) -B ../dev/uneven_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_uneven.py --source "$(SOURCE)" --out "$(OUT)"
