# Task 00428. OUT must be a fresh folder for a new run.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00413
VISION ?= $(DATA)/exp_00222
SQUARES ?= $(DATA)/exp_00411
PROBE ?= $(DATA)/exp_00412
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
EVAL_CARD ?= 0
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(EVAL_CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --probe "$(abspath $(PROBE))"
MODEL = $(BASE) --parent "$(abspath $(SQUARES))" --vision "$(abspath $(VISION))"
.PHONY: test capture verify correct check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_recenter*.py tests/test_movecheck*.py tests/test_square*.py tests/test_cursor*.py
capture:
	cd "$(DEV)" && $(GPU) recenter.py $(MODEL)
verify:
	cd "$(DEV)" && $(GPU) recenter_verify.py $(MODEL)
correct:
	cd "$(DEV)" && $(CPU) recenter_correct.py $(BASE)
check:
	cd "$(DEV)" && $(CPU) recenter_check.py $(BASE)
media:
	cd "$(DEV)" && $(CPU) recenter_media.py $(BASE)
run:
	$(MAKE) capture
	$(MAKE) verify
	$(MAKE) correct
	$(MAKE) check
	$(MAKE) media
