PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
FAST ?= $(ROOT)/exp_00072
SLOW ?= $(ROOT)/exp_00078
OUT ?= $(ROOT)/exp_00086
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_average_drift test_slower_average test_ordered_split test_persistent_change
run verify page:
	$(PYTHON) -B ../dev/average_drift.py $@ --fast "$(FAST)" --slow "$(SLOW)" --out "$(OUT)"
