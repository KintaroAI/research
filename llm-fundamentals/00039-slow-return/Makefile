PYTHON ?= ../dev/venv/bin/python
BLOCKS ?= $(HOME)/data/research/llm-fundamentals/exp_00034
MEMORY ?= $(HOME)/data/research/llm-fundamentals/exp_00036
VISITS ?= $(HOME)/data/research/llm-fundamentals/exp_00037
PRIOR ?= $(HOME)/data/research/llm-fundamentals/exp_00038
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00039
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_slow_return test_winner_learns test_second_visit test_average_alarm test_memory_alarm test_block_writing test_two_paths
run verify page:
	$(PYTHON) -B ../dev/slow_return.py $@ --prior "$(PRIOR)" --visits "$(VISITS)" --memory "$(MEMORY)" --blocks "$(BLOCKS)" --out "$(OUT)"
