# Task 00411. Choose an empty output directory for reproduction.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00396
VISION ?= $(DATA)/exp_00222
BANK ?= $(DATA)/exp_00391
REF ?= $(DATA)/exp_00394
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
OTHER = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --bank "$(abspath $(BANK))"
.PHONY: train eval check media test run
train:
	mkdir -p "$(OUT)"
	cd "$(DEV)" && $(GPU) patchlearn.py $(MODEL)
eval:
	cd "$(DEV)" && $(OTHER) patchlearn_eval.py $(MODEL) --reference "$(abspath $(REF))"
check:
	cd "$(DEV)" && $(CPU) patchlearn_scores.py $(DEST)
media:
	cd "$(DEV)" && $(CPU) patchlearn_media.py $(DEST)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_patchlearn*.py
run:
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
