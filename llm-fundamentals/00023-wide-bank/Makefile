PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00023
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_tiny_experts
run:
	$(PYTHON) -B ../dev/tiny_experts.py run --suite wide --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/tiny_experts.py verify --suite wide --out "$(OUT)"
page:
	$(PYTHON) -B ../dev/tiny_experts.py page --suite wide --out "$(OUT)"
