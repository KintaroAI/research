PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00189/001_transfer
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F188 ?= $(DATA)/exp_00188/001_exception
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F188)"
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_search_transfer.py
preflight run verify:
	timeout 720 $(PYTHON) -Bu ../dev/search_transfer.py $@ $(INPUTS)
