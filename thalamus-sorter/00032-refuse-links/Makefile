# Synthetic CPU benchmark. Python 3.10+ standard library only.
PY ?= python3
DEV := ../dev
ifeq ($(origin OUT), undefined)
ifeq ($(MAKECMDGOALS),verify)
OUT := $(HOME)/data/research/thalamus-sorter/exp_00032/001_refuse_links
else
OUT := $(shell cd $(DEV) && $(PY) -B output_name.py 32 refuse_links)
endif
endif

.PHONY: all test run verify
all: test run

test:
	cd $(DEV) && $(PY) -B -m unittest -v test_hidden_neighbors test_unknown_timing test_slow_decoys test_refuse_links

run:
	$(PY) -B $(DEV)/refuse_links.py --out "$(OUT)"

verify:
	$(PY) -B $(DEV)/refuse_links.py --verify "$(OUT)"
	$(PY) -B $(DEV)/check_refuse_links.py "$(OUT)"
