PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/column/exp_00113/001_patch_logic
SPEC := ../tasks/00104-patch-logic.json
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES := 0
export CUBLAS_WORKSPACE_CONFIG := :4096:8
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test setup run verify view
test:
	$(MAKE) -C ../dev test
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_patch_logic
setup: test
	$(PYTHON) -Bu ../dev/patch_logic.py setup --spec "$(SPEC)" --out "$(OUT)"
	$(PYTHON) -Bu ../dev/check_patch_logic.py setup --out "$(OUT)"
run:
	$(PYTHON) -Bu ../dev/patch_logic.py run --spec "$(SPEC)" --out "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/check_patch_logic.py run --out "$(OUT)"
view:
	$(PYTHON) -Bu ../dev/patch_logic_view.py --out "$(OUT)"
