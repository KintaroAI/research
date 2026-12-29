PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00186/001_lookup
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F185 ?= $(DATA)/exp_00185/001_shift
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
export CUBLAS_WORKSPACE_CONFIG := :4096:8
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F185)"
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_search_lookup.py
preflight run verify:
	timeout 900 $(PYTHON) -Bu ../dev/search_lookup.py $@ $(INPUTS)
