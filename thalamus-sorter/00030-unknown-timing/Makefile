# CPU synthetic benchmark. Python 3.10+ standard library only.
PY ?= python3
DEV := ../dev
ifeq ($(origin OUT), undefined)
ifeq ($(MAKECMDGOALS),verify)
OUT := $(HOME)/data/research/thalamus-sorter/exp_00030/001_unknown_timing
else
OUT := $(shell cd $(DEV) && $(PY) -B output_name.py 30 unknown_timing)
endif
endif

.PHONY: all test run verify
all: test run

test:
	cd $(DEV) && $(PY) -B -m unittest -v test_hidden_neighbors test_unknown_timing

run:
	$(PY) -B $(DEV)/unknown_timing.py --out "$(OUT)"

verify:
	$(PY) -B $(DEV)/unknown_timing.py --verify "$(OUT)"
	$(PY) -B $(DEV)/check_unknown_timing.py "$(OUT)"
