# Task 00416. Use an empty output directory.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00401
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
REVERSE ?= $(DATA)/exp_00243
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
	cd "$(DEV)" && $(CPU) thirdworld_inputs.py --out "$(abspath $(OUT))/stream"
train:
	cd "$(DEV)" && $(GPU) thirdworld.py $(MODEL) --discs "$(abspath $(DISCS))" --reverse "$(abspath $(REVERSE))"
eval:
	cd "$(DEV)" && $(OTHER) thirdworld_eval.py $(MODEL) $(FOLLOW)
check:
	cd "$(DEV)" && $(GPU) thirdworld_check.py $(MODEL)
scores:
	cd "$(DEV)" && $(CPU) thirdworld_scores.py $(DEST)
media:
	cd "$(DEV)" && $(CPU) thirdworld_media.py $(DEST)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_thirdworld*.py tests/test_newcomer*.py tests/test_tencontest*.py
run:
	$(MAKE) inputs
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) scores
	$(MAKE) media
