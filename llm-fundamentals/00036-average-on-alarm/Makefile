PYTHON ?= ../dev/venv/bin/python
SOURCE ?= $(HOME)/data/research/llm-fundamentals/exp_00033
BLOCKS ?= $(HOME)/data/research/llm-fundamentals/exp_00034
ALARMS ?= $(HOME)/data/research/llm-fundamentals/exp_00035
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00036
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_average_alarm test_memory_alarm test_block_writing test_matched_text test_matched_writing test_two_paths
run verify page:
	$(PYTHON) -B ../dev/average_alarm.py $@ --alarms "$(ALARMS)" --blocks "$(BLOCKS)" --source "$(SOURCE)" --out "$(OUT)"
