PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00024/001_sparse
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_sparse_discovery
run:
	$(PYTHON) -B ../dev/sparse_discovery.py --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_sparse_discovery.py "$(OUT)"
