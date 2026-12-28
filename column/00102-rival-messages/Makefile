PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00086/001_shared_pairs
PRIOR ?= $(ROOT)/exp_00091/001_crossed_pairs
PREVIOUS ?= $(ROOT)/exp_00097/001_distracting_wires
OUT ?= $(ROOT)/exp_00102/001_rival_messages
JOBS ?= 6
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00097-distracting-wires test
	cd ../dev && $(PYTHON) -B -m unittest -v test_rival_messages
run: test
	$(PYTHON) -Bu ../dev/rival_messages.py --base "$(BASE)" --prior "$(PRIOR)" --previous "$(PREVIOUS)" --out "$(OUT)" --jobs $(JOBS)
verify:
	$(PYTHON) -Bu ../dev/check_rival_messages.py --base "$(BASE)" --prior "$(PRIOR)" --previous "$(PREVIOUS)" --out "$(OUT)" --jobs $(JOBS)
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
