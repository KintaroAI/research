PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00026
SMALL ?= $(HOME)/data/research/llm-fundamentals/exp_00022
WIDE ?= $(HOME)/data/research/llm-fundamentals/exp_00023
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_tiny_experts
run:
	cd ../dev && $(abspath $(PYTHON)) -B -c 'from tiny_experts import *; run(Path("$(abspath $(OUT))/small"), "small", seed=2702)'
	cd ../dev && $(abspath $(PYTHON)) -B -c 'from tiny_experts import *; run(Path("$(abspath $(OUT))/wide"), "wide", seed=2702)'
verify:
	$(PYTHON) -B ../dev/tiny_experts.py verify --suite small --out "$(OUT)/small"
	$(PYTHON) -B ../dev/tiny_experts.py verify --suite wide --out "$(OUT)/wide"
page:
	$(PYTHON) -B ../dev/seed_comparison.py "$(OUT)" "$(SMALL)" "$(WIDE)"
