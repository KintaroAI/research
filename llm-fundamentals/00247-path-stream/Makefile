PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00247/001_online
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F232 ?= $(DATA)/exp_00232/001_stream
F240 ?= $(DATA)/exp_00240/001_prefill
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_path_stream.py
preflight run verify:
	timeout 600 $(PYTHON) -Bu ../dev/path_stream.py $@ "$(OUT)" "$(CACHE)" "$(F157)" "$(F232)" "$(F240)"
