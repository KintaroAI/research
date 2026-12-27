PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00064
SECOND ?= $(ROOT)/exp_00067
WINDOW ?= $(ROOT)/exp_00085
SHIFTS ?= $(ROOT)/exp_00087
OUT ?= $(ROOT)/exp_00094
INPUTS = --base "$(BASE)" --second "$(SECOND)" --window "$(WINDOW)" --shifts "$(SHIFTS)"
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_dream_check
run page:
	$(PYTHON) -B ../dev/dream_check.py $@ $(INPUTS) --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_dream_check.py $(INPUTS) --out "$(OUT)"
