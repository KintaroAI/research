# Task 00477. Can a path scorer learn from clicks?
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
FIRST ?= $(DATA)/exp_00452
OUT ?= $(DATA)/exp_00462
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
.PHONY: test train eval verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_mazeplan*.py tests/test_mazevalue*.py tests/test_paired*.py tests/test_mazecursor*.py tests/test_eight*.py
train:
	cd "$(DEV)" && $(GPU) mazevalue.py $(SOURCE) --first "$(abspath $(FIRST))"
eval:
	cd "$(DEV)" && $(GPU) mazeplan.py $(SOURCE) --experiment 462
verify:
	cd "$(DEV)" && $(CPU) mazeplan_verify.py $(SOURCE)
	cd "$(DEV)" && $(CPU) mazevalue_verify.py $(SOURCE) --first "$(abspath $(FIRST))"
media:
	cd "$(DEV)" && $(CPU) mazeplan_media.py $(BASE) --parent "$(abspath $(PARENT))"
run:
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) verify
	$(MAKE) media
