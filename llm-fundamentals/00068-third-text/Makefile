PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00064
OUT ?= $(ROOT)/exp_00068
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_third_text test_local_split test_cold_start test_short_returns test_fresh_excerpts
run verify page:
	$(PYTHON) -B ../dev/third_text.py $@ --base "$(BASE)" --out "$(OUT)"
