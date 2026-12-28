PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/column
OUT ?= $(ROOT)/exp_00055/001_exploration
CONTROL ?= $(ROOT)/exp_00054/001_cells
.PHONY: run score test page verify inspect
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_cell_curiosity test_random_exploration
score: test
	$(PYTHON) -B ../dev/random_exploration.py --control "$(CONTROL)" --out "$(OUT)"
page:
	$(PYTHON) -B ../dev/exploration_view.py "$(OUT)"
run: score
	$(MAKE) page
verify:
	$(PYTHON) -B ../dev/verify_random_exploration.py --control "$(CONTROL)" --out "$(OUT)"
inspect:
	$(PYTHON) -B ../dev/exploration_audit.py --out "$(OUT)"
