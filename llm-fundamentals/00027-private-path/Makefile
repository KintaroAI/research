PYTHON ?= ../dev/venv/bin/python
SOURCE ?= $(HOME)/data/research/llm-fundamentals/exp_00022
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00027
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_private_path test_two_paths
run verify page:
	$(PYTHON) -B ../dev/private_path.py $@ --source "$(SOURCE)" --out "$(OUT)"
