# Task 00380. Change only optimizer retention at identical rates.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00365
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
SEVENTH ?= $(DATA)/exp_00363
SEVENBACK ?= $(DATA)/exp_00364
CARD ?= 1
SCORE_WORKERS ?= 8
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --discs "$(abspath $(DISCS))"
START = --seventh "$(abspath $(SEVENTH))" --sevenback "$(abspath $(SEVENBACK))"
.PHONY: test train eval check media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_ratepair*.py tests/test_sevenback*.py tests/test_seventh*.py tests/test_journey*.py tests/test_guard*.py tests/test_temper*.py tests/test_resident*.py tests/test_nearby*.py tests/test_cohere*.py tests/test_relative*.py tests/test_buffer*.py
train:
	cd "$(DEV)" && $(GPU) ratepair_train.py $(MODEL) $(START)
eval:
	cd "$(DEV)" && $(GPU) ratepair_eval.py $(MODEL) $(START) --workers $(SCORE_WORKERS)
check:
	cd "$(DEV)" && $(GPU) ratepair_check.py $(MODEL) $(START) --workers $(SCORE_WORKERS) --replay
media:
	cd "$(DEV)" && $(CPU) ratepair_media.py $(MODEL) --sevenback "$(abspath $(SEVENBACK))"
run:
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
