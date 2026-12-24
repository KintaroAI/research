# Task 00427. OUT must be a fresh folder for a new run.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00412
VISION ?= $(DATA)/exp_00222
SQUARES ?= $(DATA)/exp_00411
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
EVAL_CARD ?= 0
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(EVAL_CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --parent "$(abspath $(SQUARES))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
.PHONY: test capture verify fit check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_movecheck*.py tests/test_square*.py tests/test_cursor*.py
capture:
	cd "$(DEV)" && $(GPU) movecheck.py $(MODEL)
verify:
	cd "$(DEV)" && $(GPU) movecheck_features.py $(MODEL)
fit:
	cd "$(DEV)" && $(CPU) movecheck_fit.py $(BASE)
check:
	cd "$(DEV)" && $(CPU) movecheck_stats.py $(BASE)
media:
	cd "$(DEV)" && $(CPU) movecheck_media.py $(BASE)
run:
	$(MAKE) capture
	$(MAKE) verify
	$(MAKE) fit
	$(MAKE) check
	$(MAKE) media
