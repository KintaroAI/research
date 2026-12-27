PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00064
PLAIN ?= $(ROOT)/exp_00068
OUT ?= $(ROOT)/exp_00074
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_swapped_vowels test_third_text test_local_split test_cold_start test_short_returns test_fresh_excerpts
run verify page:
	$(PYTHON) -B ../dev/swapped_vowels.py $@ --base "$(BASE)" --plain "$(PLAIN)" --out "$(OUT)"
