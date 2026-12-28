PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00037/001_uneven
CONTROL ?= $(ROOT)/exp_00060/001_admission
OUT ?= $(ROOT)/exp_00062/001_votes
ARGS = --source "$(SOURCE)" --control "$(CONTROL)" --out "$(OUT)"

.PHONY: run test verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_limited_memory test_early_admission test_vote_age
run: test
	$(PYTHON) -B ../dev/vote_age.py $(ARGS)
verify:
	$(PYTHON) -B ../dev/verify_vote_age.py $(ARGS)
