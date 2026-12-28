PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00086/001_shared_pairs
OUT ?= $(ROOT)/exp_00088/001_transfer_pairs
JOBS ?= 4
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run verify compare
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_transfer_pairs
run: test
	$(PYTHON) -B ../dev/transfer_pairs.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
verify:
	$(PYTHON) -B ../dev/check_transfer_pairs.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
