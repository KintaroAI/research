PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00037/001_uneven
CONTROL ?= $(ROOT)/exp_00038/001_limited
OUT ?= $(ROOT)/exp_00060/001_admission
ARGS = --source "$(SOURCE)" --control "$(CONTROL)" --out "$(OUT)"

.PHONY: run test verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_limited_memory test_early_admission
run: test
	$(PYTHON) -B ../dev/early_admission.py $(ARGS)
verify:
	$(PYTHON) -B ../dev/verify_early_admission.py $(ARGS)
