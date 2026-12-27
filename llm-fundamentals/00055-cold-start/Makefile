PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00055
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_cold_start test_long_absence test_recruit test_short_returns test_two_paths test_fresh_excerpts
run verify page:
	$(PYTHON) -B ../dev/cold_start.py $@ --out "$(OUT)"
