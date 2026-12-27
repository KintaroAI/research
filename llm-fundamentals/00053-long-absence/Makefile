PYTHON ?= ../dev/venv/bin/python
BASE ?= $(HOME)/data/research/llm-fundamentals/exp_00045
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00053
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_long_absence test_recruit test_short_returns test_two_paths test_fresh_excerpts
run verify page:
	$(PYTHON) -B ../dev/long_absence.py $@ --base "$(BASE)" --out "$(OUT)"
