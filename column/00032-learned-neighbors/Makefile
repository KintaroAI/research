PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00032/001_connections
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_learned_neighbors
run:
	$(PYTHON) -B ../dev/learned_neighbors.py --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/check_learned_neighbors.py "$(OUT)"
