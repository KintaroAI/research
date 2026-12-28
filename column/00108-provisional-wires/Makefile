PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00086/001_shared_pairs
REFERENCE ?= $(ROOT)/exp_00102/001_rival_messages
PRIOR ?= $(ROOT)/exp_00106/001_distinct_witnesses
OUT ?= $(ROOT)/exp_00108/001_provisional_wires
JOBS ?= 4
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00106-distinct-witnesses test
	cd ../dev && $(PYTHON) -B -m unittest -v test_provisional_wires
run: test
	$(PYTHON) -Bu ../dev/provisional_wires.py --base "$(BASE)" --reference "$(REFERENCE)" --prior "$(PRIOR)" --out "$(OUT)" --jobs $(JOBS)
verify:
	$(PYTHON) -Bu ../dev/check_provisional_wires.py --base "$(BASE)" --reference "$(REFERENCE)" --prior "$(PRIOR)" --out "$(OUT)" --jobs $(JOBS)
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
