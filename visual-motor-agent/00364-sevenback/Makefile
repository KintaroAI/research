# Task 00379. Continue both policies from the exact same state.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00364
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PARENT ?= $(DATA)/exp_00290
CAL ?= $(DATA)/exp_00300
JOURNEY ?= $(DATA)/exp_00351
SEVENTH ?= $(DATA)/exp_00363
CARD ?= 1
WORKERS ?= 32
SCORE_WORKERS ?= 8
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))"
START = --seventh "$(abspath $(SEVENTH))"
KEYS = --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))" --journey "$(abspath $(JOURNEY))"
.PHONY: test inputs route train eval check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_sevenback*.py tests/test_seventh*.py tests/test_journey*.py tests/test_guard*.py tests/test_temper*.py tests/test_resident*.py tests/test_nearby*.py tests/test_cohere*.py tests/test_relative*.py tests/test_buffer*.py
inputs:
	cd "$(DEV)" && $(CPU) sevenback_inputs.py $(MODEL) $(START) --workers $(WORKERS)
route:
	cd "$(DEV)" && $(CPU) sevenback_route.py $(DEST) $(START) $(KEYS)
train:
	cd "$(DEV)" && $(GPU) sevenback_train.py $(MODEL) $(START)
eval:
	cd "$(DEV)" && $(GPU) sevenback_eval.py $(MODEL) $(START) --workers $(SCORE_WORKERS)
	cd "$(DEV)" && $(CPU) sevenback_visits.py $(DEST) $(START)
check:
	cd "$(DEV)" && $(GPU) sevenback_check.py $(MODEL) $(START) $(KEYS) --workers $(SCORE_WORKERS) --replay
media:
	cd "$(DEV)" && $(CPU) sevenback_media.py $(MODEL)
run:
	$(MAKE) inputs
	$(MAKE) route
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
