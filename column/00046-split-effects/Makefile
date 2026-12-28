PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00044/001_variable
MATCHED ?= $(ROOT)/exp_00045/001_matched
OUT ?= $(ROOT)/exp_00046/001_effects
INPUTS = --source "$(SOURCE)" --matched "$(MATCHED)"
.PHONY: run test coverage verify page
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_unknown_count test_variable_count test_matched_moves test_split_effects
coverage:
	$(PYTHON) -B ../dev/split_effects.py $(INPUTS) --coverage
run: test coverage
	$(PYTHON) -B ../dev/split_effects.py $(INPUTS) --out "$(OUT)"
	$(MAKE) page
page:
	$(PYTHON) -B ../dev/effects_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_split_effects.py $(INPUTS) --out "$(OUT)"
