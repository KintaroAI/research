# Synthetic CPU benchmark. Requires Python 3.10+ and the standard library.
PY ?= python3
DEV := ../dev
OUT ?= $(shell cd $(DEV) && $(PY) -B output_name.py 29 hidden_neighbors)

.PHONY: all test run verify
all: test run

test:
	cd $(DEV) && $(PY) -B -m unittest -v test_hidden_neighbors

run:
	$(PY) -B $(DEV)/hidden_neighbors.py --out "$(OUT)"

verify:
	$(PY) -B $(DEV)/hidden_neighbors.py --verify "$(OUT)"
