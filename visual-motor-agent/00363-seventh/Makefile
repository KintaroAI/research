# Task 00378. Continue both policies from the exact same state.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00363
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00290
CAL ?= $(DATA)/exp_00300
JOURNEY ?= $(DATA)/exp_00351
CARD ?= 1
WORKERS ?= 16
SCORE_WORKERS ?= 8
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))"
START = --journey "$(abspath $(JOURNEY))"
KEYS = --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))"
.PHONY: test inputs route train eval check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_seventh*.py tests/test_journey*.py tests/test_guard*.py tests/test_temper*.py tests/test_resident*.py tests/test_nearby*.py tests/test_cohere*.py tests/test_relative*.py tests/test_buffer*.py
inputs:
	cd "$(DEV)" && $(CPU) seventh_inputs.py $(MODEL) $(START) --workers $(WORKERS)
route:
	cd "$(DEV)" && $(CPU) seventh_route.py $(DEST) --vision "$(abspath $(VISION))" $(START) $(KEYS)
train:
	cd "$(DEV)" && $(GPU) seventh_train.py $(MODEL) $(START)
eval:
	cd "$(DEV)" && $(GPU) seventh_eval.py $(MODEL) --workers $(SCORE_WORKERS)
check:
	cd "$(DEV)" && $(GPU) seventh_check.py $(MODEL) $(START) $(KEYS) --workers $(SCORE_WORKERS) --replay
media:
	cd "$(DEV)" && $(CPU) seventh_media.py $(MODEL)
run:
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
