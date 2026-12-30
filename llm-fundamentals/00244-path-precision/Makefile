PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00244/001_precision
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F158 ?= $(DATA)/exp_00158/001_names
F223 ?= $(DATA)/exp_00223/001_front
F228 ?= $(DATA)/exp_00228/001_scatter
F230 ?= $(DATA)/exp_00230/001_canopy
F236 ?= $(DATA)/exp_00236/001_paths
F240 ?= $(DATA)/exp_00240/001_prefill
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F158)" "$(F223)" "$(F228)" "$(F230)" "$(F236)" "$(F240)"
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_path_precision.py
preflight run verify:
	timeout 600 $(PYTHON) -Bu ../dev/path_precision.py $@ $(INPUTS)
