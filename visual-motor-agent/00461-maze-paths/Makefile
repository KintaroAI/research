# Task 00476. Can four or eight imagined steps improve the first decision?
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00461
VISION ?= $(DATA)/exp_00451
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
PARENT ?= $(DATA)/exp_00453
BASE = --out "$(abspath $(OUT))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
SOURCE = $(MODEL) --parent "$(abspath $(PARENT))"
.PHONY: test eval verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_mazeplan*.py tests/test_paired*.py tests/test_mazecursor*.py tests/test_eight*.py
eval:
	cd "$(DEV)" && $(GPU) mazeplan.py $(SOURCE) --experiment 461
verify:
	cd "$(DEV)" && $(CPU) mazeplan_verify.py $(SOURCE)
media:
	cd "$(DEV)" && $(CPU) mazeplan_media.py $(BASE) --parent "$(abspath $(PARENT))"
run:
	$(MAKE) eval
	$(MAKE) verify
	$(MAKE) media
