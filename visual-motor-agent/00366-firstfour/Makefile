# Task 00381. Keep a 32-update confirmation delay with a short first block.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00366
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
SEVENTH ?= $(DATA)/exp_00363
SEVENBACK ?= $(DATA)/exp_00364
PARENT ?= $(DATA)/exp_00290
CAL ?= $(DATA)/exp_00300
JOURNEY ?= $(DATA)/exp_00351
CARD ?= 1
SCORE_WORKERS ?= 8
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))"
START = --seventh "$(abspath $(SEVENTH))" --sevenback "$(abspath $(SEVENBACK))"
KEYS = --parent "$(abspath $(PARENT))" --cal "$(abspath $(CAL))" --journey "$(abspath $(JOURNEY))"
.PHONY: test route train eval check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_firstfour*.py tests/test_ratepair*.py tests/test_sevenback*.py tests/test_seventh*.py tests/test_journey*.py tests/test_guard*.py tests/test_temper*.py tests/test_resident*.py tests/test_nearby*.py tests/test_cohere*.py tests/test_relative*.py tests/test_buffer*.py
route:
	cd "$(DEV)" && $(CPU) firstfour_route.py $(DEST) $(START) $(KEYS)
train:
	cd "$(DEV)" && $(GPU) firstfour_train.py $(MODEL) $(START)
eval:
	cd "$(DEV)" && $(GPU) firstfour_eval.py $(MODEL) $(START) --workers $(SCORE_WORKERS)
check:
	cd "$(DEV)" && $(GPU) firstfour_check.py $(MODEL) $(START) $(KEYS) --workers $(SCORE_WORKERS) --replay
media:
	cd "$(DEV)" && $(CPU) firstfour_media.py $(MODEL) --sevenback "$(abspath $(SEVENBACK))"
run:
	$(MAKE) route
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
