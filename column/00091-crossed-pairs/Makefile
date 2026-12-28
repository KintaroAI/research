PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00086/001_shared_pairs
PRIOR ?= $(ROOT)/exp_00088/001_transfer_pairs
OUT ?= $(ROOT)/exp_00091/001_crossed_pairs
JOBS ?= 4
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00088-transfer-pairs test
	cd ../dev && $(PYTHON) -B -m unittest -v test_crossed_pairs
run: test
	$(PYTHON) -B ../dev/crossed_pairs.py --base "$(BASE)" --prior "$(PRIOR)" --out "$(OUT)" --jobs $(JOBS)
verify:
	$(PYTHON) -B ../dev/check_crossed_pairs.py --base "$(BASE)" --prior "$(PRIOR)" --out "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
