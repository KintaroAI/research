PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00064
SECOND ?= $(ROOT)/exp_00067
PILOT ?= $(ROOT)/exp_00082
REPEAT ?= $(ROOT)/exp_00085
OUT ?= $(ROOT)/exp_00089
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_parent_returns test_second_window test_copy_window test_third_branch test_third_text test_short_returns
run verify page:
	$(PYTHON) -B ../dev/parent_returns.py $@ --base "$(BASE)" --second "$(SECOND)" --pilot "$(PILOT)" --repeat "$(REPEAT)" --out "$(OUT)"
