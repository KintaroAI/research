PYTHON ?= python3
WORKERS ?= 16
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00044/001_variable
PRIOR ?= $(ROOT)/exp_00047/001_context
OUT ?= $(ROOT)/exp_00053/001_shared
CONTROL ?= $(ROOT)/exp_00052/001_pairs
INPUTS = --source "$(SOURCE)" --prior "$(PRIOR)" --control "$(CONTROL)"
.PHONY: run score test coverage verify page
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_cue_reliability test_practice_selection test_family_balance test_borrowed_curiosity test_fresh_pairs test_shared_questions
coverage:
	$(PYTHON) -B ../dev/shared_questions.py $(INPUTS) --coverage
score: test coverage
	$(PYTHON) -B ../dev/shared_questions.py $(INPUTS) --workers $(WORKERS) --out "$(OUT)"
run: score
	$(MAKE) page
page:
	$(PYTHON) -B ../dev/shared_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_shared_questions.py $(INPUTS) --workers $(WORKERS) --out "$(OUT)"
