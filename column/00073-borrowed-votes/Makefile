PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00071/001_recall
OUT ?= $(ROOT)/exp_00073/002_borrowed
JOBS ?= 4
export CUDA_VISIBLE_DEVICES :=
ARGS = --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)

.PHONY: test run verify compare
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_learned_neighbors test_four_links test_parity_links test_single_partner test_reopen_links test_supported_pairs test_rule_reset test_pair_recall test_borrowed_votes
run: test
	$(PYTHON) -B ../dev/borrowed_votes.py $(ARGS)
verify:
	$(PYTHON) -B ../dev/check_borrowed_votes.py $(ARGS)
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
