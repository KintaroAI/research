PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00243/001_gate
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F158 ?= $(DATA)/exp_00158/001_names
F223 ?= $(DATA)/exp_00223/001_front
F228 ?= $(DATA)/exp_00228/001_scatter
F236 ?= $(DATA)/exp_00236/001_paths
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F158)" "$(F223)" "$(F228)" "$(F236)"
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_path_gate.py
preflight run verify:
	timeout 600 $(PYTHON) -Bu ../dev/path_gate.py $@ $(INPUTS)
