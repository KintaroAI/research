PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00113/001_patch_logic
OUT ?= $(ROOT)/exp_00114/001_cue_endpoints
SPEC := ../tasks/00105-cue-endpoints.json
ARGS := --spec "$(SPEC)" --base "$(BASE)" --out "$(OUT)"
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES := 0
export CUBLAS_WORKSPACE_CONFIG := :4096:8
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test setup run verify view
test:
	$(MAKE) -C ../00113-patch-logic test
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_cue_endpoints
setup: test
	$(PYTHON) -Bu ../dev/cue_endpoints.py setup $(ARGS)
	$(PYTHON) -Bu ../dev/check_cue_endpoints.py setup $(ARGS)
run:
	$(PYTHON) -Bu ../dev/cue_endpoints.py run $(ARGS)
verify:
	$(PYTHON) -Bu ../dev/check_cue_endpoints.py run $(ARGS)
view:
	$(PYTHON) -Bu ../dev/cue_endpoints_view.py --out "$(OUT)"
