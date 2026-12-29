PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00113/001_patch_logic
SELECTORS ?= $(ROOT)/exp_00115/001_all_endpoints/All
REFERENCE ?= $(ROOT)/exp_00116/001_recursive_reuse
OUT ?= $(ROOT)/exp_00117/001_release_selector
SPEC := ../tasks/00108-release-selector.json
ARGS := --spec "$(SPEC)" --base "$(BASE)" --selectors "$(SELECTORS)" --reference "$(REFERENCE)" --out "$(OUT)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test setup run verify view
test:
	$(MAKE) -C ../00116-recursive-reuse test CUDA_VISIBLE_DEVICES=
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_release_selector
setup: test
	$(PYTHON) -Bu ../dev/release_selector.py setup $(ARGS)
	$(PYTHON) -Bu ../dev/check_release_selector.py setup $(ARGS)
run:
	$(PYTHON) -Bu ../dev/release_selector.py run $(ARGS)
verify:
	$(PYTHON) -Bu ../dev/check_release_selector.py run $(ARGS)
view:
	$(PYTHON) -Bu ../dev/release_selector_view.py --out "$(OUT)"
