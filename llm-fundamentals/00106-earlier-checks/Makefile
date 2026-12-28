PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
SOURCE ?= $(ROOT)/exp_00098
CONTROL ?= $(ROOT)/exp_00100
OUT ?= $(ROOT)/exp_00106
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_access_backup test_backup_patience test_earlier_checks
run: test
	$(PYTHON) -Bu ../dev/earlier_checks.py --source "$(SOURCE)" --control "$(CONTROL)" --out "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/verify_earlier.py --source "$(SOURCE)" --control "$(CONTROL)" --out "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/earlier_page.py "$(OUT)"
