# Task 00465. Frozen codec in both alignments.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00450
VISION ?= $(DATA)/exp_00444
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
.PHONY: test eval verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_pairedvision*.py tests/test_mazecursor*.py tests/test_eight*.py tests/test_movingboard*.py tests/test_cursorblock*.py tests/test_square*.py
eval:
	cd "$(DEV)" && $(GPU) pairedvision.py $(MODEL)
verify:
	cd "$(DEV)" && $(CPU) pairedvision_verify.py $(MODEL)
	cd "$(DEV)" && $(CPU) pairedvision_contrast.py $(BASE)
media:
	cd "$(DEV)" && $(CPU) pairedvision_media.py $(BASE)
run:
	$(MAKE) eval
	$(MAKE) verify
	$(MAKE) media
