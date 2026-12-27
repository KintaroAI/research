# Synthetic CPU benchmark. Python 3.10+ standard library only.
PY ?= python3
DEV := ../dev
ifeq ($(origin OUT), undefined)
ifeq ($(MAKECMDGOALS),verify)
OUT := $(HOME)/data/research/thalamus-sorter/exp_00033/001_discount_activity
else
OUT := $(shell cd $(DEV) && $(PY) -B output_name.py 33 discount_activity)
endif
endif

.PHONY: all test run verify
all: test run

test:
	cd $(DEV) && $(PY) -B -m unittest -v test_hidden_neighbors test_unknown_timing test_slow_decoys test_refuse_links test_discount_activity

run:
	$(PY) -B $(DEV)/discount_activity.py --out "$(OUT)"

verify:
	$(PY) -B $(DEV)/discount_activity.py --verify "$(OUT)"
	$(PY) -B $(DEV)/check_discount_activity.py "$(OUT)"
