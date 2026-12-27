PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00076
ORIGINAL ?= $(ROOT)/exp_00077
OUT ?= $(ROOT)/exp_00079
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_word_boundaries test_hidden_context
run verify page:
	$(PYTHON) -B ../dev/word_boundaries.py $@ --base "$(BASE)" --original "$(ORIGINAL)" --out "$(OUT)"
