PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00064
BACKUP ?= $(ROOT)/exp_00098
LOCK ?= $(ROOT)/exp_00099
OUT ?= $(ROOT)/exp_00100
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test run backup prior verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_access_backup test_access_prior
run: backup prior
backup:
	$(PYTHON) -Bu ../dev/access_backup.py --source "$(BACKUP)" --out "$(OUT)/backup"
prior:
	$(PYTHON) -Bu ../dev/access_prior.py --base "$(BASE)" --source "$(LOCK)" --out "$(OUT)/prior"
verify:
	$(PYTHON) -Bu ../dev/verify_access.py --source "$(BACKUP)" --lock "$(LOCK)" --out "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/access_page.py "$(OUT)"
