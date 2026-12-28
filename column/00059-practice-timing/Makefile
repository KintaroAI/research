PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/column
OUT ?= $(ROOT)/exp_00059/001_timing
CONTROL ?= $(ROOT)/exp_00058/001_live

.PHONY: run test verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_cell_curiosity test_live_practice test_practice_timing
run: test
	$(PYTHON) -B ../dev/practice_timing.py --control "$(CONTROL)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_practice_timing.py --control "$(CONTROL)" --out "$(OUT)"
