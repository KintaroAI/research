PYTHON ?= ../dev/venv/bin/python
SOURCE ?= $(HOME)/data/research/llm-fundamentals/exp_00022
REF ?= $(HOME)/data/research/llm-fundamentals/exp_00027
SMALL ?= $(HOME)/data/research/llm-fundamentals/exp_00028
LONG ?= $(HOME)/data/research/llm-fundamentals/exp_00030
BASE ?= $(HOME)/data/research/llm-fundamentals/exp_00031
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00032
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_small_specialist test_two_paths
run verify page:
	$(PYTHON) -B ../dev/small_rate.py $@ --base "$(BASE)" --long "$(LONG)" --small "$(SMALL)" --ref "$(REF)" --source "$(SOURCE)" --out "$(OUT)"
