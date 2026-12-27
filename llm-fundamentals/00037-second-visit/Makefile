PYTHON ?= ../dev/venv/bin/python
BLOCKS ?= $(HOME)/data/research/llm-fundamentals/exp_00034
MEMORY ?= $(HOME)/data/research/llm-fundamentals/exp_00036
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00037
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_second_visit test_average_alarm test_memory_alarm test_block_writing test_two_paths
run verify page:
	$(PYTHON) -B ../dev/second_visit.py $@ --memory "$(MEMORY)" --blocks "$(BLOCKS)" --out "$(OUT)"
