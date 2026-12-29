PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00113/001_patch_logic
REFERENCE ?= $(ROOT)/exp_00114/001_cue_endpoints
OUT ?= $(ROOT)/exp_00115/001_all_endpoints
SPEC := ../tasks/00106-all-endpoints.json
ARGS := --spec "$(SPEC)" --base "$(BASE)" --reference "$(REFERENCE)" --out "$(OUT)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES := 0
export CUBLAS_WORKSPACE_CONFIG := :4096:8
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test setup run verify view
test:
	$(MAKE) -C ../00114-cue-endpoints test
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_all_endpoints
setup: test
	$(PYTHON) -Bu ../dev/all_endpoints.py setup $(ARGS)
	$(PYTHON) -Bu ../dev/check_all_endpoints.py setup $(ARGS)
run:
	$(PYTHON) -Bu ../dev/all_endpoints.py run $(ARGS)
verify:
	$(PYTHON) -Bu ../dev/check_all_endpoints.py run $(ARGS)
view:
	$(PYTHON) -Bu ../dev/all_endpoints_view.py --out "$(OUT)"
