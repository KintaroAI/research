PYTHON ?= python3
OUT ?= $(HOME)/data/research/column/exp_00027/001_agreement
.PHONY: test run verify
test:
	cd ../dev && $(PYTHON) -B -m unittest -v test_local_agreement
run:
	$(PYTHON) -B ../dev/local_agreement.py --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_local_agreement.py "$(OUT)"
