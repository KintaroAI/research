PYTHON ?= python3
ROOT ?= $(HOME)/data/research/column
C33 ?= $(ROOT)/exp_00033/001_tiles
C35 ?= $(ROOT)/exp_00035/001_balanced
OUT ?= $(ROOT)/exp_00036/001_discovery
.PHONY: run test verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_discover_groups
run: test
	$(PYTHON) -B ../dev/discover_groups.py --tiles "$(C33)" --balanced "$(C35)" --out "$(OUT)"
	$(PYTHON) -B ../dev/discover_groups_view.py "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_discover_groups.py --tiles "$(C33)" --balanced "$(C35)" --out "$(OUT)"
