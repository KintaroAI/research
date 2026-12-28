PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00101/001_unique_rule
OUT ?= $(ROOT)/exp_00103/001_wait_for_evidence
JOBS ?= 5
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00101-unique-rule test
	cd ../dev && $(PYTHON) -B -m unittest -v test_wait_for_evidence
run: test
	$(PYTHON) -Bu ../dev/wait_for_evidence.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
verify:
	$(PYTHON) -Bu ../dev/check_wait_for_evidence.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
