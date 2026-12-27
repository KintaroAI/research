PYTHON ?= ../dev/venv/bin/python
BASE ?= $(HOME)/data/research/llm-fundamentals/exp_00042
PRIOR ?= $(HOME)/data/research/llm-fundamentals/exp_00046
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00047
export CUDA_VISIBLE_DEVICES :=
export OMP_NUM_THREADS := 4
export MKL_NUM_THREADS := 4
export OPENBLAS_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_unbroken test_endings_in_context test_independent_mlp test_small_networks test_matched_text test_two_paths
run verify page:
	$(PYTHON) -B ../dev/unbroken.py $@ --base "$(BASE)" --prior "$(PRIOR)" --out "$(OUT)"
