PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00064
SHIFTS ?= $(ROOT)/exp_00087
RETURNS ?= $(ROOT)/exp_00089
OUT ?= $(ROOT)/exp_00097
INPUTS = --base "$(BASE)" --shifts "$(SHIFTS)" --returns "$(RETURNS)" --out "$(OUT)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_branch_size
run page:
	$(PYTHON) -B ../dev/branch_size.py $@ $(INPUTS)
verify:
	$(PYTHON) -B ../dev/verify_branch_size.py $(INPUTS)
.PHONY: inspect
inspect:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -B ../dev/inspect_symbol_map.py "$(OUT)"
