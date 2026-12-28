PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00111/001_request_input
OUT ?= $(ROOT)/exp_00112/001_recent_history
JOBS ?= 2
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run verify compare
test:
	$(MAKE) -C ../00111-request-input test
	cd ../dev && $(PYTHON) -B -m unittest -v test_recent_history
run: test
	$(PYTHON) -Bu ../dev/recent_history.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
verify:
	$(PYTHON) -Bu ../dev/check_recent_history.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
