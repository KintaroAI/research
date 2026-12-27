PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
SOURCE ?= $(ROOT)/exp_00098
CONTROL ?= $(ROOT)/exp_00100
OUT ?= $(ROOT)/exp_00105
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test run
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_access_backup test_backup_patience
run: test
	$(PYTHON) -Bu ../dev/backup_patience.py --source "$(SOURCE)" --control "$(CONTROL)" --out "$(OUT)"
.PHONY: verify page
verify:
	$(PYTHON) -Bu ../dev/verify_patience.py --source "$(SOURCE)" --control "$(CONTROL)" --out "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/patience_page.py "$(OUT)"
