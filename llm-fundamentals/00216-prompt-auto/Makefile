PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00216/001_auto
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F158 ?= $(DATA)/exp_00158/001_names
F189 ?= $(DATA)/exp_00189/001_transfer
F195 ?= $(DATA)/exp_00195/001_recall
F212 ?= $(DATA)/exp_00212/001_retry
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F158)" "$(F195)" "$(F189)" "$(F212)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_prompt_auto.py
preflight run verify:
	timeout 900 $(PYTHON) -Bu ../dev/prompt_auto.py $@ $(INPUTS)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 900 $(PYTHON) -B ../dev/audit216.py "$(OUT)" "$(CACHE)" "$(F158)" "$(F189)" "$(F212)"
