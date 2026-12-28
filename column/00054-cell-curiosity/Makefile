PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/column/exp_00054/001_cells
.PHONY: run score test page verify coverage
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_cell_curiosity
score: test
	$(PYTHON) -B ../dev/cell_curiosity.py --out "$(OUT)"
page:
	$(PYTHON) -B ../dev/cell_curiosity_view.py "$(OUT)"
run: score
	$(MAKE) page
verify:
	$(PYTHON) -B ../dev/verify_cell_curiosity.py --out "$(OUT)"
coverage:
	$(PYTHON) -B ../dev/cell_coverage.py --out "$(OUT)"
