PYTHON ?= ../dev/venv/bin/python
BLOCKS ?= $(HOME)/data/research/llm-fundamentals/exp_00034
MEMORY ?= $(HOME)/data/research/llm-fundamentals/exp_00036
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00040
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_short_returns test_fresh_excerpts test_slow_return test_winner_learns test_second_visit test_two_paths
run verify page:
	$(PYTHON) -B ../dev/short_returns.py $@ --memory "$(MEMORY)" --blocks "$(BLOCKS)" --out "$(OUT)"
