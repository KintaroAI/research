PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
SOURCE ?= $(ROOT)/exp_00037/001_uneven
OUT ?= $(ROOT)/exp_00038/001_limited
.PHONY: run test verify page
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_limited_memory
run: test
	$(PYTHON) -B ../dev/limited_memory.py --source "$(SOURCE)" --out "$(OUT)"
	$(MAKE) page
page:
	$(PYTHON) -B ../dev/limited_memory_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_limited_memory.py --source "$(SOURCE)" --out "$(OUT)"
