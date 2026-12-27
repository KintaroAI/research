# Synthetic CPU benchmark. Python 3.10+ standard library only.
PY ?= python3
DEV := ../dev
ifeq ($(origin OUT), undefined)
ifeq ($(MAKECMDGOALS),verify)
OUT := $(HOME)/data/research/thalamus-sorter/exp_00031/001_slow_decoys
else
OUT := $(shell cd $(DEV) && $(PY) -B output_name.py 31 slow_decoys)
endif
endif

.PHONY: all test run verify
all: test run

test:
	cd $(DEV) && $(PY) -B -m unittest -v test_hidden_neighbors test_unknown_timing test_slow_decoys

run:
	$(PY) -B $(DEV)/slow_decoys.py --out "$(OUT)"

verify:
	$(PY) -B $(DEV)/slow_decoys.py --verify "$(OUT)"
	$(PY) -B $(DEV)/check_slow_decoys.py "$(OUT)"
