PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00215/001_votes
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F158 ?= $(DATA)/exp_00158/001_names
F195 ?= $(DATA)/exp_00195/001_recall
F210 ?= $(DATA)/exp_00210/001_span
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F158)" "$(F195)" "$(F210)"
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_offset_attention.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_remote_votes.py
preflight run verify:
	timeout 720 $(PYTHON) -Bu ../dev/remote_votes.py $@ $(INPUTS)
