PYTHON ?= ../dev/venv/bin/python
SOURCE ?= $(HOME)/data/research/llm-fundamentals/exp_00022
REF ?= $(HOME)/data/research/llm-fundamentals/exp_00027
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00028
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_private_embedding test_private_path test_two_paths
run verify page:
	$(PYTHON) -B ../dev/private_embedding.py $@ --ref "$(REF)" --source "$(SOURCE)" --out "$(OUT)"
