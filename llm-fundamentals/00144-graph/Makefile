PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00144/001_graph
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: preflight run verify
preflight:
	$(PYTHON) -Bu ../dev/crossed_graph.py setup "$(OUT)"
run:
	$(PYTHON) -Bu ../dev/crossed_graph.py run "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/crossed_graph.py verify "$(OUT)"
