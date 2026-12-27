PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00037/001_uneven
OUT ?= $(ROOT)/exp_00039/001_recursive
.PHONY: run test verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_recursive_actions
run: test
	$(PYTHON) -B ../dev/recursive_actions.py --source "$(SOURCE)" --root "$(ROOT)" --out "$(OUT)"
	$(PYTHON) -B ../dev/recursive_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_recursive_actions.py --source "$(SOURCE)" --root "$(ROOT)" --out "$(OUT)"
