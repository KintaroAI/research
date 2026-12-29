PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00213/001_bridge
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F199 ?= $(DATA)/exp_00199/001_replay
F201 ?= $(DATA)/exp_00201/001_pilot
F210 ?= $(DATA)/exp_00210/001_span
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
export CUBLAS_WORKSPACE_CONFIG := :4096:8
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_branch_bridge.py
preflight run verify:
	timeout 1080 $(PYTHON) -Bu ../dev/branch_bridge.py $@ "$(OUT)" "$(CACHE)" "$(F157)" "$(F199)" "$(F201)" "$(F210)"
