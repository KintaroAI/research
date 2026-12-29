PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00159/001_cost
F156 ?= $(HOME)/data/research/llm-fundamentals/exp_00156/001_stories
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_normalized_cost.py
preflight:
	$(PYTHON) -Bu ../dev/normalized_cost.py setup "$(OUT)" "$(F156)"
run:
	$(PYTHON) -Bu ../dev/normalized_cost.py run "$(OUT)" "$(F156)"
verify:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -Bu ../dev/check_normalized_cost.py "$(OUT)" "$(F156)"
