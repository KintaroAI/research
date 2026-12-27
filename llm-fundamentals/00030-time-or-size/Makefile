PYTHON ?= ../dev/venv/bin/python
SOURCE ?= $(HOME)/data/research/llm-fundamentals/exp_00022
REF ?= $(HOME)/data/research/llm-fundamentals/exp_00027
SMALL ?= $(HOME)/data/research/llm-fundamentals/exp_00028
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00030
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_continue_private test_private_embedding test_private_path test_two_paths
run verify page:
	$(PYTHON) -B ../dev/continue_private.py $@ --small "$(SMALL)" --ref "$(REF)" --source "$(SOURCE)" --out "$(OUT)"
.PHONY: sensitivity
sensitivity:
	$(PYTHON) -B ../dev/repeat_scores.py --small "$(SMALL)" --ref "$(REF)" --source "$(SOURCE)" --out "$(OUT)"
