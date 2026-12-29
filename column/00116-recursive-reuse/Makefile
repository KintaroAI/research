PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00113/001_patch_logic
SELECTORS ?= $(ROOT)/exp_00115/001_all_endpoints/All
OUT ?= $(ROOT)/exp_00116/001_recursive_reuse
SPEC := ../tasks/00107-recursive-reuse.json
ARGS := --spec "$(SPEC)" --base "$(BASE)" --selectors "$(SELECTORS)" --out "$(OUT)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test setup run verify view
test:
	$(MAKE) -C ../00115-all-endpoints test CUDA_VISIBLE_DEVICES=
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_recursive_reuse
setup: test
	$(PYTHON) -Bu ../dev/recursive_reuse.py setup $(ARGS)
	$(PYTHON) -Bu ../dev/check_recursive_reuse.py setup $(ARGS)
run:
	$(PYTHON) -Bu ../dev/recursive_reuse.py run $(ARGS)
verify:
	$(PYTHON) -Bu ../dev/check_recursive_reuse.py run $(ARGS)
view:
	$(PYTHON) -Bu ../dev/recursive_reuse_view.py --out "$(OUT)"
