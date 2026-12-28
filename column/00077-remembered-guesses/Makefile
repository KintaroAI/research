PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
BASE ?= $(ROOT)/exp_00075/001_one_vote
OUT ?= $(ROOT)/exp_00077/001_remembered_guesses
JOBS ?= 4
export CUDA_VISIBLE_DEVICES :=
ARGS = --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)

.PHONY: test run verify compare
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_learned_neighbors test_four_links test_parity_links test_single_partner test_reopen_links test_supported_pairs test_rule_reset test_pair_recall test_borrowed_votes test_one_vote test_remembered_guesses
run: test
	$(PYTHON) -B ../dev/remembered_guesses.py $(ARGS)
verify:
	$(PYTHON) -B ../dev/check_remembered_guesses.py $(ARGS)
compare:
	test -n "$(REPEAT)"
	cmp "$(OUT)/summary.json" "$(REPEAT)/summary.json"
	cmp "$(OUT)/evidence.json" "$(REPEAT)/evidence.json"
	cmp "$(OUT)/comparison.html" "$(REPEAT)/comparison.html"
