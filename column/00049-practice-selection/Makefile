PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00044/001_variable
PRIOR ?= $(ROOT)/exp_00047/001_context
OUT ?= $(ROOT)/exp_00049/001_selection
INPUTS = --source "$(SOURCE)" --prior "$(PRIOR)"
.PHONY: run test coverage verify page
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_cue_reliability test_practice_selection
coverage:
	$(PYTHON) -B ../dev/practice_selection.py $(INPUTS) --coverage
run: test coverage
	$(PYTHON) -B ../dev/practice_selection.py $(INPUTS) --out "$(OUT)"
	$(MAKE) page
page:
	$(PYTHON) -B ../dev/selection_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_practice_selection.py $(INPUTS) --out "$(OUT)"
