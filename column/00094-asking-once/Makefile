PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00086/001_shared_pairs
PRIOR ?= $(ROOT)/exp_00091/001_crossed_pairs
OUT ?= $(ROOT)/exp_00094/001_asking_once
JOBS ?= 6
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00091-crossed-pairs test
	cd ../dev && $(PYTHON) -B -m unittest -v test_asking_once
run: test
	$(PYTHON) -B ../dev/asking_once.py --base "$(BASE)" --prior "$(PRIOR)" --out "$(OUT)" --jobs $(JOBS)
verify:
	$(PYTHON) -B ../dev/check_asking_once.py --base "$(BASE)" --prior "$(PRIOR)" --out "$(OUT)" --jobs $(JOBS)
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
