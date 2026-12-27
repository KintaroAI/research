PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00018/001_saturation
.PHONY: test run verify

test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_neighbor_cells test_order_branches test_trace_saturation

run:
	$(PYTHON) -B ../dev/trace_saturation.py --out "$(OUT)"

verify:
	$(PYTHON) -B ../dev/verify_trace_saturation.py "$(OUT)"
