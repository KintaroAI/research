# Task 00413. Choose an empty output directory for reproduction.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00398
VISION ?= $(DATA)/exp_00222
BANK ?= $(DATA)/exp_00391
PRIORPAIR ?= $(DATA)/exp_00396
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
OTHER = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
COMPARE = --study 398 --prior "$(abspath $(PRIORPAIR))"
MODEL = $(DEST) --vision "$(abspath $(VISION))" --bank "$(abspath $(BANK))"
.PHONY: train eval check media test run
train:
	mkdir -p "$(OUT)"
	cd "$(DEV)" && $(GPU) tilemix.py $(MODEL) $(COMPARE)
eval:
	cd "$(DEV)" && $(OTHER) tilemix_eval.py $(MODEL) --study 398
check:
	cd "$(DEV)" && $(CPU) tilemix_scores.py $(DEST) $(COMPARE)
media:
	cd "$(DEV)" && $(CPU) tilemix_media.py $(DEST) $(COMPARE)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_tilemix*.py tests/test_tileratio.py
run:
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) media
