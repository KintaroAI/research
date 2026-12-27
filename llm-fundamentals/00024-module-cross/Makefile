PYTHON ?= ../dev/venv/bin/python
SOURCE ?= $(HOME)/data/research/llm-fundamentals/exp_00022
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00024
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 8
export MKL_NUM_THREADS := 8
export OPENBLAS_NUM_THREADS := 1

.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_module_cross
run verify page:
	$(PYTHON) -B ../dev/module_cross.py $@ --source "$(SOURCE)" --out "$(OUT)"
