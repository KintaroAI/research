PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00198/001_recursive
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F190 ?= $(DATA)/exp_00190/001_message
F191 ?= $(DATA)/exp_00191/001_recipient
F194 ?= $(DATA)/exp_00194/001_pair
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
export CUBLAS_WORKSPACE_CONFIG := :4096:8
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F190)" "$(F191)" "$(F194)"
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_summary_recursive.py
preflight run verify:
	timeout 480 $(PYTHON) -Bu ../dev/summary_recursive.py $@ $(INPUTS)
.PHONY: audit
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit198.py "$(OUT)" "$(CACHE)"
