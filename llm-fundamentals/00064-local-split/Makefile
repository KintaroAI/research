PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00058
ALARM ?= $(ROOT)/exp_00063
OUT ?= $(ROOT)/exp_00064
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_local_split test_longer_comparison test_cold_start test_fast_opening test_long_absence test_recruit test_short_returns test_two_paths test_fresh_excerpts
run verify page:
	$(PYTHON) -B ../dev/local_split.py $@ --base "$(BASE)" --alarm "$(ALARM)" --out "$(OUT)"
