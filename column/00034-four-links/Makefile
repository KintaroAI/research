PYTHON ?= python3
BASE ?= $(HOME)/data/research/column/exp_00032/001_connections
OUT ?= $(HOME)/data/research/column/exp_00034/001_four_links
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_learned_neighbors test_four_links
run:
	$(PYTHON) -B ../dev/four_links.py --base "$(BASE)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/check_four_links.py --base "$(BASE)" --out "$(OUT)"
.PHONY: page
page:
	$(PYTHON) -B ../dev/four_links_view.py --base "$(BASE)" --out "$(OUT)"
