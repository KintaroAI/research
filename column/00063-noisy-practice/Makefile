PYTHON ?= python3
BASE ?= $(HOME)/data/research/column/exp_00061/001_noisy_links
OUT ?= $(HOME)/data/research/column/exp_00063/003_noisy_practice
JOBS ?= 4
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_learned_neighbors test_four_links test_noisy_links test_noisy_practice
run:
	$(PYTHON) -B ../dev/noisy_practice.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
verify:
	$(PYTHON) -B ../dev/check_noisy_practice.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
