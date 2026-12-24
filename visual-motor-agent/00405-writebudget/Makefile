# Task 00420. Use an empty output directory.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00405
VISION ?= $(DATA)/exp_00222
DISCS ?= $(DATA)/exp_00241
MILLION ?= $(DATA)/exp_00402
PILOT ?= $(DATA)/exp_00403
CONTROL ?= $(DATA)/exp_00404
CARD ?= 0
EVAL_CARD ?= 1
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
CUDA = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
GPU = $(CUDA) CUDA_VISIBLE_DEVICES=$(CARD) $(TORCH) -Bu
OTHER = $(CUDA) CUDA_VISIBLE_DEVICES=$(EVAL_CARD) $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
PAIR = $(DEST) --control "$(abspath $(CONTROL))"
SOURCE = $(PAIR) --vision "$(abspath $(VISION))" --million "$(abspath $(MILLION))" --pilot "$(abspath $(PILOT))"
.PHONY: train eval check scores media test run
train:
	cd "$(DEV)" && $(GPU) writebudget.py train $(SOURCE) --discs "$(abspath $(DISCS))"
eval:
	cd "$(DEV)" && $(OTHER) writebudget.py eval $(DEST) --vision "$(abspath $(VISION))" $(FOLLOW)
check:
	cd "$(DEV)" && $(GPU) writebudget_check.py $(SOURCE)
scores:
	cd "$(DEV)" && $(CPU) writebudget_recount.py $(PAIR)
	cd "$(DEV)" && $(CPU) writebudget_scores.py $(PAIR)
media:
	cd "$(DEV)" && $(CPU) writebudget_media.py $(PAIR)
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_writebudget*.py tests/test_ratecontrol*.py tests/test_salience*.py
run:
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) check
	$(MAKE) scores
	$(MAKE) media
