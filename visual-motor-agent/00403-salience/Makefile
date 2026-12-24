# Task 00418. Use an empty output directory.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00403
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
PREVIOUS401 ?= $(DATA)/exp_00401
CARD ?= 0
EVAL_CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
OTHER = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
MODEL = $(DEST) --vision "$(abspath $(VISION))"
SOURCE = $(MODEL) --previous "$(abspath $(PREVIOUS401))"
.PHONY: train eval check scores media test run
train:
	cd "$(DEV)" && $(GPU) salience.py $(SOURCE) --discs "$(abspath $(DISCS))"
eval:
	cd "$(DEV)" && $(OTHER) salience_eval.py $(MODEL) $(FOLLOW)
check:
	cd "$(DEV)" && $(GPU) salience_check.py $(SOURCE)
scores:
	cd "$(DEV)" && $(CPU) salience_eval.py $(DEST) --recount
	cd "$(DEV)" && $(CPU) salience_scores.py $(DEST)
media:
	cd "$(DEV)" && $(CPU) salience_media.py $(DEST)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_salience*.py tests/test_thirdworld.py tests/test_tencontest*.py
run:
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) scores
	$(MAKE) media
