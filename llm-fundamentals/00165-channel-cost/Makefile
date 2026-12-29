PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00165/001_cost
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_channel_cost.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_channel_reference.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_check_channel_cost.py
preflight:
	$(PYTHON) -Bu ../dev/channel_cost.py setup "$(OUT)"
run:
	$(PYTHON) -Bu ../dev/channel_cost.py run "$(OUT)"
verify:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -Bu ../dev/check_channel_cost.py "$(OUT)"
.PHONY: page
page:
	$(PYTHON) -B ../dev/show_channel_cost.py "$(OUT)"
