PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/column
OUT ?= $(ROOT)/exp_00058/001_live
.PHONY: run test verify score
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_cell_curiosity test_practice_frequency test_live_practice
run: test
	$(PYTHON) -B ../dev/live_practice.py --out "$(OUT)"
	$(MAKE) score
score:
	$(PYTHON) -B ../dev/live_score.py --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_live_practice.py --out "$(OUT)"
