# Task 00415. Use an empty output directory.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00400
VISION ?= $(DATA)/exp_00222
BANK ?= $(DATA)/exp_00391
CARD ?= 1
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
OTHER = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))"
.PHONY: inputs train eval check scores media test run
inputs:
	mkdir -p "$(OUT)"
	cd "$(DEV)" && $(CPU) newcomer_inputs.py --out "$(abspath $(OUT))/stream"
train:
	cd "$(DEV)" && $(GPU) newcomer.py $(MODEL) --bank "$(abspath $(BANK))"
eval:
	cd "$(DEV)" && $(OTHER) newcomer_eval.py $(MODEL) --bank "$(abspath $(BANK))" $(FOLLOW)
check:
	cd "$(DEV)" && $(GPU) newcomer_check.py $(MODEL)
scores:
	cd "$(DEV)" && $(CPU) newcomer_scores.py $(DEST)
media:
	cd "$(DEV)" && $(CPU) newcomer_media.py $(DEST)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_newcomer*.py tests/test_tencontest*.py
run:
	$(MAKE) inputs
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) scores
	$(MAKE) media
