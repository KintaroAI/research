PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00210/001_span
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F158 ?= $(DATA)/exp_00158/001_names
F195 ?= $(DATA)/exp_00195/001_recall
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F158)" "$(F195)"
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_local_span.py
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_span_probe.py
preflight run verify:
	timeout 720 $(PYTHON) -Bu ../dev/span_probe.py $@ $(INPUTS)
