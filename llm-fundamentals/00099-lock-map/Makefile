PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00064
OUT ?= $(ROOT)/exp_00099
INPUTS = --base "$(BASE)" --out "$(OUT)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_lock_map
run:
	$(PYTHON) -B ../dev/lock_map.py $(INPUTS)
verify:
	$(PYTHON) -B ../dev/verify_lock_map.py $(INPUTS)
page:
	$(PYTHON) -B ../dev/lock_map_page.py "$(OUT)"
