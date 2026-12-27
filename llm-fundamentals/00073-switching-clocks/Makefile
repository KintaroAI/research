PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
SOURCE ?= $(ROOT)/exp_00062
BASE ?= $(ROOT)/exp_00070
OUT ?= $(ROOT)/exp_00073
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
export OPENBLAS_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_switching_clocks test_identical_endings test_private_transformers
run verify page:
	$(PYTHON) -B ../dev/switching_clocks.py $@ --source "$(SOURCE)" --base "$(BASE)" --out "$(OUT)"
