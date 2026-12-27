PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00042
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_independent_mlp test_small_networks test_matched_text
run verify page:
	$(PYTHON) -B ../dev/small_networks.py $@ --out "$(OUT)"
.PHONY: audit
audit:
	$(PYTHON) -B ../dev/check_networks.py "$(OUT)"
.PHONY: overlap
overlap:
	$(PYTHON) -B ../dev/network_overlap.py --out "$(OUT)"
