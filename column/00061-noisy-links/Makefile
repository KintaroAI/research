PYTHON ?= python3
BASE ?= $(HOME)/data/research/column/exp_00034/001_four_links
OUT ?= $(HOME)/data/research/column/exp_00061/001_noisy_links
JOBS ?= 4
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_learned_neighbors test_four_links test_noisy_links
run:
	$(PYTHON) -B ../dev/noisy_links.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
verify:
	$(PYTHON) -B ../dev/check_noisy_links.py --base "$(BASE)" --out "$(OUT)" --jobs $(JOBS)
