PYTHON ?= ../dev/venv/bin/python
SOURCE ?= $(HOME)/data/research/llm-fundamentals/exp_00033
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00034
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_block_writing test_matched_text test_matched_writing test_two_paths
run verify page:
	$(PYTHON) -B ../dev/block_writing.py $@ --source "$(SOURCE)" --out "$(OUT)"
