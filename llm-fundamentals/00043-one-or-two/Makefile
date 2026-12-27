PYTHON ?= ../dev/venv/bin/python
SOURCE ?= $(HOME)/data/research/llm-fundamentals/exp_00033
BLOCKS ?= $(HOME)/data/research/llm-fundamentals/exp_00034
PAIR ?= $(HOME)/data/research/llm-fundamentals/exp_00041
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00043
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_one_or_two test_small_steps test_short_returns test_fresh_excerpts
run verify page:
	$(PYTHON) -B ../dev/one_or_two.py $@ --source "$(SOURCE)" --blocks "$(BLOCKS)" --pair "$(PAIR)" --out "$(OUT)"
