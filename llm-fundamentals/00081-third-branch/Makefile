PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00064
SECOND ?= $(ROOT)/exp_00067
PLAIN ?= $(ROOT)/exp_00068
ORDERED ?= $(ROOT)/exp_00072
ALTERED ?= $(ROOT)/exp_00074
OUT ?= $(ROOT)/exp_00081
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_third_branch test_swapped_vowels test_third_text test_cold_start test_short_returns
run verify page:
	$(PYTHON) -B ../dev/third_branch.py $@ --base "$(BASE)" --second "$(SECOND)" --plain "$(PLAIN)" --ordered "$(ORDERED)" --altered "$(ALTERED)" --out "$(OUT)"
