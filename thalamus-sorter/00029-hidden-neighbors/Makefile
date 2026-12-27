# Synthetic CPU benchmark. Requires Python 3.10+ and the standard library.
PY ?= python3
DEV := ../dev
ifeq ($(origin OUT), undefined)
ifeq ($(MAKECMDGOALS),verify)
OUT := $(HOME)/data/research/thalamus-sorter/exp_00029/001_hidden_neighbors
else
OUT := $(shell cd $(DEV) && $(PY) -B output_name.py 29 hidden_neighbors)
endif
endif

.PHONY: all test run verify
all: test run

test:
	cd $(DEV) && $(PY) -B -m unittest -v test_hidden_neighbors

run:
	$(PY) -B $(DEV)/hidden_neighbors.py --out "$(OUT)"

verify:
	$(PY) -B $(DEV)/hidden_neighbors.py --verify "$(OUT)"
	$(PY) -B $(DEV)/check_hidden_neighbors.py "$(OUT)"
