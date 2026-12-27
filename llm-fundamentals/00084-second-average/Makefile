PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00064
ALARM ?= $(ROOT)/exp_00071
PILOT ?= $(ROOT)/exp_00078
SECOND ?= $(ROOT)/exp_00067
OUT ?= $(ROOT)/exp_00084
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_second_average test_slower_average test_ordered_split test_persistent_change test_broad_change test_local_split test_cold_start test_short_returns test_fresh_excerpts
run verify page:
	$(PYTHON) -B ../dev/second_average.py $@ --base "$(BASE)" --alarm "$(ALARM)" --pilot "$(PILOT)" --second "$(SECOND)" --out "$(OUT)"
