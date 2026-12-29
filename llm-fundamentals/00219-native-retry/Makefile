PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00219/001_retry
F158 ?= $(DATA)/exp_00158/001_names
F195 ?= $(DATA)/exp_00195/001_recall
F202 ?= $(DATA)/exp_00202/001_long
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export CUBLAS_WORKSPACE_CONFIG := :4096:8
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(F158)" "$(F195)" "$(F202)"
.PHONY: test preflight run verify audit
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_native_retry.py
preflight run verify:
	timeout 420 $(PYTHON) -Bu ../dev/native_retry.py $@ $(INPUTS)
audit:
	CUDA_VISIBLE_DEVICES="" timeout 420 $(PYTHON) -B ../dev/audit219.py $(INPUTS)
