PYTHON ?= ../dev/venv/bin/python
SOURCE ?= $(HOME)/data/research/llm-fundamentals/exp_00033
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00045
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_recruit test_small_steps test_short_returns test_fresh_excerpts test_average_alarm test_memory_alarm test_two_paths
run verify page:
	$(PYTHON) -B ../dev/recruit.py $@ --source "$(SOURCE)" --out "$(OUT)"
