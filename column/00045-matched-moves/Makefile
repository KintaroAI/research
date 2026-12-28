PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00044/001_variable
OUT ?= $(ROOT)/exp_00045/001_matched
.PHONY: run test coverage verify page
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_unknown_count test_variable_count test_matched_moves
coverage:
	$(PYTHON) -B ../dev/matched_moves.py --source "$(SOURCE)" --coverage
run: test coverage
	$(PYTHON) -B ../dev/matched_moves.py --source "$(SOURCE)" --out "$(OUT)"
	$(MAKE) page
page:
	$(PYTHON) -B ../dev/matched_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_matched_moves.py --source "$(SOURCE)" --out "$(OUT)"
