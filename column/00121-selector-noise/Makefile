PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00113/001_patch_logic
SELECTORS ?= $(ROOT)/exp_00115/001_all_endpoints/All
REFERENCE ?= $(ROOT)/exp_00118/001_selector_rate
HISTORY ?= $(ROOT)/exp_00120/001_selector_online
OUT ?= $(ROOT)/exp_00121/001_selector_noise
SPEC := ../tasks/00112-selector-noise.json
ARGS := --spec "$(SPEC)" --base "$(BASE)" --selectors "$(SELECTORS)" --reference "$(REFERENCE)" --history "$(HISTORY)" --out "$(OUT)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test setup run verify view
test:
	$(MAKE) -C ../00120-selector-online test CUDA_VISIBLE_DEVICES=
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_selector_noise
setup: test
	$(PYTHON) -Bu ../dev/selector_noise.py setup $(ARGS)
	$(PYTHON) -Bu ../dev/check_selector_noise.py setup $(ARGS)
run:
	$(PYTHON) -Bu ../dev/selector_noise.py run $(ARGS)
verify:
	$(PYTHON) -Bu ../dev/check_selector_noise.py run $(ARGS)
view:
	$(PYTHON) -Bu ../dev/selector_noise_view.py --out "$(OUT)"
