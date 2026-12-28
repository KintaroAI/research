PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00086/001_shared_pairs
PRIOR ?= $(ROOT)/exp_00091/001_crossed_pairs
OUT ?= $(ROOT)/exp_00096/001_unfamiliar_messages
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test run verify compare
test:
	$(MAKE) -C ../00091-crossed-pairs test
	cd ../dev && $(PYTHON) -B -m unittest -v test_unfamiliar_messages
run: test
	$(PYTHON) -B ../dev/unfamiliar_messages.py --base "$(BASE)" --prior "$(PRIOR)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/check_unfamiliar_messages.py --base "$(BASE)" --prior "$(PRIOR)" --out "$(OUT)"
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
