# Task 00282. OUT should be empty and CACHE a fresh local path (3.4 GiB).
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00267
CACHE ?= $(OUT)/features
VISION ?= $(DATA)/exp_00222
PARENT ?= $(DATA)/exp_00263
SOURCE ?= $(DATA)/exp_00266
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DATASETS = --cache "$(abspath $(CACHE))" --source "$(abspath $(SOURCE))"
GPU_DATA = $(DATASETS) --vision "$(abspath $(VISION))"
DEST = --out "$(abspath $(OUT))"

.NOTPARALLEL:
.PHONY: test cache train evaluate score probe check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_reserve_*.py
cache:
	cd ../dev && $(GPU) reserve_cache.py $(GPU_DATA) --parent "$(abspath $(PARENT))"
	mkdir -p "$(abspath $(OUT))"
	cp "$(abspath $(CACHE))/manifest.json" "$(abspath $(OUT))/"
train:
	cd ../dev && $(GPU) reserve_train.py $(DEST) $(GPU_DATA)
evaluate:
	cd ../dev && $(GPU) reserve_eval.py $(DEST) $(GPU_DATA)
score:
	cd ../dev && $(CPU) reserve_scores.py $(DEST)
probe:
	cd ../dev && $(CPU) reserve_probe.py $(DEST) $(DATASETS)
check:
	cd ../dev && $(CPU) reserve_audit.py $(DEST) --source "$(abspath $(SOURCE))"
	cd ../dev && $(CPU) reserve_checks.py $(DEST) $(DATASETS)
media:
	cd ../dev && $(CPU) reserve_media.py $(DEST)
run: cache train evaluate score probe check media
