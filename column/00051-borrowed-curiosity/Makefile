PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00044/001_variable
PRIOR ?= $(ROOT)/exp_00047/001_context
OUT ?= $(ROOT)/exp_00051/001_curiosity
INPUTS = --source "$(SOURCE)" --prior "$(PRIOR)"
.PHONY: run score test coverage verify page
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_cue_reliability test_practice_selection test_family_balance test_borrowed_curiosity
coverage:
	$(PYTHON) -B ../dev/borrowed_curiosity.py $(INPUTS) --coverage
score: test coverage
	$(PYTHON) -B ../dev/borrowed_curiosity.py $(INPUTS) --out "$(OUT)"
run: score
	$(MAKE) page
page:
	$(PYTHON) -B ../dev/curiosity_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_borrowed_curiosity.py $(INPUTS) --out "$(OUT)"
