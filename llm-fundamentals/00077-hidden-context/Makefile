PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00076
OUT ?= $(ROOT)/exp_00077
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
export OPENBLAS_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_hidden_context test_split_trees test_packed_branches
run verify page:
	$(PYTHON) -B ../dev/hidden_context.py $@ --base "$(BASE)" --out "$(OUT)"
