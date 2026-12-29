PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00113/001_patch_logic
SELECTORS ?= $(ROOT)/exp_00115/001_all_endpoints/All
REFERENCE ?= $(ROOT)/exp_00117/001_release_selector
OUT ?= $(ROOT)/exp_00118/001_selector_rate
SPEC := ../tasks/00109-selector-rate.json
ARGS := --spec "$(SPEC)" --base "$(BASE)" --selectors "$(SELECTORS)" --reference "$(REFERENCE)" --out "$(OUT)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test setup run verify view
test:
	$(MAKE) -C ../00117-release-selector test CUDA_VISIBLE_DEVICES=
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_selector_rate
setup: test
	$(PYTHON) -Bu ../dev/selector_rate.py setup $(ARGS)
	$(PYTHON) -Bu ../dev/check_selector_rate.py setup $(ARGS)
run:
	$(PYTHON) -Bu ../dev/selector_rate.py run $(ARGS)
verify:
	$(PYTHON) -Bu ../dev/check_selector_rate.py run $(ARGS)
view:
	$(PYTHON) -Bu ../dev/selector_rate_view.py --out "$(OUT)"
