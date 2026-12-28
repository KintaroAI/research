PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00044/001_variable
OUT ?= $(ROOT)/exp_00047/001_context
.PHONY: run test census verify page
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_split_effects test_ambiguous_context
census:
	$(PYTHON) -B ../dev/ambiguous_context.py --source "$(SOURCE)" --census
run: test census
	$(PYTHON) -B ../dev/ambiguous_context.py --source "$(SOURCE)" --out "$(OUT)"
	$(MAKE) page
page:
	$(PYTHON) -B ../dev/context_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_ambiguous_context.py --source "$(SOURCE)" --out "$(OUT)"
