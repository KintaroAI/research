PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00022
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_tiny_experts
run:
	$(PYTHON) -B ../dev/tiny_experts.py run --suite small --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/tiny_experts.py verify --suite small --out "$(OUT)"
page:
	$(PYTHON) -B ../dev/tiny_experts.py page --suite small --out "$(OUT)"

.PHONY: manifest
manifest:
	$(PYTHON) -B ../dev/write_checksums.py "$(OUT)"
