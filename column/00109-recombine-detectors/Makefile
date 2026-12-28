PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00107/001_context_bits
OUT ?= $(ROOT)/exp_00109/001_recombine_detectors
JOBS ?= 4
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00107-context-bits test
	cd ../dev && $(PYTHON) -B -m unittest -v test_recombine_detectors
run: test
	$(PYTHON) -Bu ../dev/recombine_detectors.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
verify:
	$(PYTHON) -Bu ../dev/check_recombine_detectors.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
