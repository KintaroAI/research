PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00051
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_retrain_experts test_one_or_two test_small_steps test_short_returns test_fresh_excerpts test_memory_alarm test_average_alarm test_two_paths
run verify page:
	$(PYTHON) -B ../dev/retrain_experts.py $@ --out "$(OUT)"
