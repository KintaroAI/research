PYTHON ?= ../dev/venv/bin/python
SOURCE ?= $(HOME)/data/research/llm-fundamentals/exp_00025
TRAIN ?= $(HOME)/data/research/llm-fundamentals/exp_00022
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00029
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 2
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 2
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_two_paths test_byte_selector
run verify page:
	$(PYTHON) -B ../dev/byte_selector.py $@ --source "$(SOURCE)" --train "$(TRAIN)" --out "$(OUT)"
