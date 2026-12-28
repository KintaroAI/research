PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00105/001_visible_changes
OUT ?= $(ROOT)/exp_00107/001_context_bits
JOBS ?= 4
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00105-visible-changes test
	cd ../dev && $(PYTHON) -B -m unittest -v test_context_bits
run: test
	$(PYTHON) -Bu ../dev/context_bits.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
verify:
	$(PYTHON) -Bu ../dev/check_context_bits.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
