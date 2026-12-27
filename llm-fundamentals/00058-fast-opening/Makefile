PYTHON ?= ../dev/venv/bin/python
BASE ?= $(HOME)/data/research/llm-fundamentals/exp_00055
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00058
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_fast_opening test_cold_start test_long_absence test_recruit test_short_returns test_two_paths test_fresh_excerpts
run verify page:
	$(PYTHON) -B ../dev/fast_opening.py $@ --base "$(BASE)" --out "$(OUT)"
