PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00034/001_four_links
OUT ?= $(ROOT)/exp_00065/001_parity
JOBS ?= 4
export CUDA_VISIBLE_DEVICES :=
ARGS = --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)

.PHONY: test run verify compare
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_learned_neighbors test_four_links test_parity_links
run: test
	$(PYTHON) -B ../dev/parity_links.py $(ARGS)
verify:
	$(PYTHON) -B ../dev/check_parity_links.py $(ARGS)
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
