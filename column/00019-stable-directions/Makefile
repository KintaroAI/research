PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00019/001_directions
.PHONY: test run verify

test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_neighbor_cells test_order_branches test_trace_saturation test_stable_directions

run:
	$(PYTHON) -B ../dev/stable_directions.py --out "$(OUT)"

verify:
	$(PYTHON) -B ../dev/verify_stable_directions.py "$(OUT)"
