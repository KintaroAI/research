PYTHON ?= python3
BASE ?= $(HOME)/data/research/column/exp_00063/003_noisy_practice
OUT ?= $(HOME)/data/research/column/exp_00064/003_waiting_pairs
JOBS ?= 4
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_learned_neighbors test_four_links test_noisy_links test_noisy_practice test_waiting_pairs
run:
	$(PYTHON) -B ../dev/waiting_pairs.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
verify:
	$(PYTHON) -B ../dev/check_waiting_pairs.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
