PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00096
OUT ?= $(ROOT)/exp_00098
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_rolling_backup test_early_branch test_return_access
run page:
	$(PYTHON) -Bu ../dev/rolling_backup.py $@ --base "$(BASE)" --out "$(OUT)"
verify:
	CUDA_VISIBLE_DEVICES= $(PYTHON) -B ../dev/verify_rolling_backup.py --base "$(BASE)" --out "$(OUT)"
