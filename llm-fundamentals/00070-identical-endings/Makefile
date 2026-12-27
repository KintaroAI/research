PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
SOURCE ?= $(ROOT)/exp_00062
OUT ?= $(ROOT)/exp_00070
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
export OPENBLAS_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_identical_endings test_private_transformers test_small_networks
run verify page:
	$(PYTHON) -B ../dev/identical_endings.py $@ --source "$(SOURCE)" --out "$(OUT)"
