PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00086/001_shared_pairs
PRIOR ?= $(ROOT)/exp_00091/001_crossed_pairs
CLEAN ?= $(ROOT)/exp_00096/001_unfamiliar_messages
OUT ?= $(ROOT)/exp_00097/001_distracting_wires
JOBS ?= 3
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00096-unfamiliar-messages test
	cd ../dev && $(PYTHON) -B -m unittest -v test_distracting_wires
run: test
	$(PYTHON) -Bu ../dev/distracting_wires.py --base "$(BASE)" --prior "$(PRIOR)" --clean "$(CLEAN)" --out "$(OUT)" --jobs $(JOBS)
verify:
	$(PYTHON) -Bu ../dev/check_distracting_wires.py --base "$(BASE)" --prior "$(PRIOR)" --clean "$(CLEAN)" --out "$(OUT)" --jobs $(JOBS)
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
