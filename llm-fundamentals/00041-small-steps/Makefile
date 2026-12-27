PYTHON ?= ../dev/venv/bin/python
BLOCKS ?= $(HOME)/data/research/llm-fundamentals/exp_00034
MEMORY ?= $(HOME)/data/research/llm-fundamentals/exp_00036
PRIOR ?= $(HOME)/data/research/llm-fundamentals/exp_00040
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00041
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_small_steps test_short_returns test_fresh_excerpts test_slow_return test_winner_learns test_second_visit test_two_paths
run verify page:
	$(PYTHON) -B ../dev/small_steps.py $@ --prior "$(PRIOR)" --memory "$(MEMORY)" --blocks "$(BLOCKS)" --out "$(OUT)"
