# Task 00221. Frozen visual routing and intervention on existing activations.
DATA ?= $(HOME)/data/research/visual-motor-agent
PREVIOUS ?= $(DATA)/exp_00205
TAPES ?= $(DATA)/exp_00196
OUT ?= $(DATA)/exp_00206
DEST := $(abspath $(OUT))
IMAGES ?= $(DEST)/images
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
PYTHON ?= ./venv/bin/python
CARD1 ?= 0
CARD2 ?= 1
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD$*) CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
BASE = --previous "$(abspath $(PREVIOUS))" --out "$(DEST)"
SEED = $(BASE) --seed $*
.PHONY: test run tables media
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_sparse_route.py tests/test_sparse_hidden.py
run: seed1 seed2
seed%:
	@mkdir -p "$(DEST)"
	cd ../dev && $(GPU) OMP_NUM_THREADS=2 $(TORCH) -Bu sparse_route.py $(SEED) --tapes "$(abspath $(TAPES))"
	cd ../dev && $(GPU) OMP_NUM_THREADS=4 $(TORCH) -Bu sparse_hidden.py $(SEED)
	cd ../dev && $(GPU) OMP_NUM_THREADS=2 $(TORCH) -Bu sparse_dispatch.py $(SEED)
tables:
	cd ../dev && $(CPU) sparse_tables.py $(BASE)
media:
	cd ../dev && $(CPU) sparse_media.py --out "$(DEST)" --images "$(abspath $(IMAGES))"
	cd ../dev && $(CPU) sparse_signature.py --out "$(DEST)" --images "$(abspath $(IMAGES))"
