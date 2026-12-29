PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00188/001_exception
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F185 ?= $(DATA)/exp_00185/001_shift
F186 ?= $(DATA)/exp_00186/001_lookup
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
export CUBLAS_WORKSPACE_CONFIG := :4096:8
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F185)" "$(F186)"
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_search_exception.py
preflight run verify:
	timeout 720 $(PYTHON) -Bu ../dev/search_exception.py $@ $(INPUTS)
