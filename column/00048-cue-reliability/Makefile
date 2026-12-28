PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00044/001_variable
PRIOR ?= $(ROOT)/exp_00047/001_context
OUT ?= $(ROOT)/exp_00048/001_reliability
INPUTS = --source "$(SOURCE)" --prior "$(PRIOR)"
.PHONY: run test coverage verify page
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_ambiguous_context test_cue_reliability
coverage:
	$(PYTHON) -B ../dev/cue_reliability.py $(INPUTS) --coverage
run: test coverage
	$(PYTHON) -B ../dev/cue_reliability.py $(INPUTS) --out "$(OUT)"
	$(MAKE) page
page:
	$(PYTHON) -B ../dev/reliability_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_cue_reliability.py $(INPUTS) --out "$(OUT)"
