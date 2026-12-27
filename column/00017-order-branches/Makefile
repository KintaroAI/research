PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00017/001_order
.PHONY: test run

test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_neighbor_cells test_order_branches

run:
	$(PYTHON) -B ../dev/order_branches.py --out "$(OUT)"
