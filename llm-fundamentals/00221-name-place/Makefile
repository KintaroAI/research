PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00221/001_place
CACHE ?= /tmp/tinystories-f146
F158 ?= $(DATA)/exp_00158/001_names
F195 ?= $(DATA)/exp_00195/001_recall
F202 ?= $(DATA)/exp_00202/001_long
F217 ?= $(DATA)/exp_00217/001_shift
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export CUBLAS_WORKSPACE_CONFIG := :4096:8
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: test preflight run verify
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_name_place.py
preflight run verify:
	timeout 720 $(PYTHON) -Bu ../dev/name_place.py $@ "$(OUT)" "$(CACHE)" "$(F158)" "$(F195)" "$(F202)" "$(F217)"
