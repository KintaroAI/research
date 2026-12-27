PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
SOURCE ?= $(ROOT)/exp_00042
OUT ?= $(ROOT)/exp_00062
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
export OPENBLAS_NUM_THREADS := 1
export CUBLAS_WORKSPACE_CONFIG := :4096:8
.PHONY: test run verify audit page
test:
	cd ../dev && CUDA_VISIBLE_DEVICES= $(abspath $(PYTHON)) -B -m unittest -v test_private_transformers test_independent_mlp test_small_networks test_matched_text
run verify audit page:
	$(PYTHON) -B ../dev/private_transformers.py $@ --source "$(SOURCE)" --out "$(OUT)"
