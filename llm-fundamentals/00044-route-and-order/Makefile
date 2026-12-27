PYTHON ?= ../dev/venv/bin/python
BASE ?= $(HOME)/data/research/llm-fundamentals/exp_00042
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00044
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_route_and_order test_independent_mlp test_small_networks test_matched_text
run verify page:
	$(PYTHON) -B ../dev/route_and_order.py $@ --base "$(BASE)" --out "$(OUT)"
