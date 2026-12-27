PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00042
PRIOR ?= $(ROOT)/exp_00046
ORDERED ?= $(ROOT)/exp_00047
TREE ?= $(ROOT)/exp_00048
OUT ?= $(ROOT)/exp_00049
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_cautious test_suffix_tree test_matched_text test_small_networks
run verify page:
	$(PYTHON) -B ../dev/cautious.py $@ --base "$(BASE)" --prior "$(PRIOR)" --ordered "$(ORDERED)" --tree "$(TREE)" --out "$(OUT)"
