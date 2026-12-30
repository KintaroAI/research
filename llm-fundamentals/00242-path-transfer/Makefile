PYTHON ?= ../dev/venv/bin/python
DATA ?= $(HOME)/data/research/llm-fundamentals
OUT ?= $(DATA)/exp_00242/001_transfer
CACHE ?= /tmp/tinystories-f146
F157 ?= $(DATA)/exp_00157/001_stories
F158 ?= $(DATA)/exp_00158/001_names
F228 ?= $(DATA)/exp_00228/001_scatter
F235 ?= $(DATA)/exp_00235/001_deep
F239 ?= $(DATA)/exp_00239/001_fidelity
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
INPUTS = "$(OUT)" "$(CACHE)" "$(F157)" "$(F158)" "$(F228)" "$(F235)" "$(F239)"
.PHONY: test prepare preflight run verify audit check_control
test:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/test_path_transfer.py
prepare:
	CUDA_VISIBLE_DEVICES="" timeout 900 $(PYTHON) -Bu ../dev/path_transfer.py $@ $(INPUTS)
preflight run verify check_control:
	timeout 600 $(PYTHON) -Bu ../dev/path_transfer.py $@ $(INPUTS)
	$(if $(filter verify,$@),$(MAKE) --no-print-directory audit)
audit:
	CUDA_VISIBLE_DEVICES="" $(PYTHON) -B ../dev/audit242.py "$(OUT)"
