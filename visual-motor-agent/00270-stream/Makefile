# Task 00285. OUT should be empty and CACHE a fresh local path (9 GiB).
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00270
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
.PHONY: test cache train evaluate score live check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_stream_*.py
cache:
	cd ../dev && $(GPU) stream_cache.py $(GPU_DATA) --parent "$(abspath $(PARENT))"
	mkdir -p "$(abspath $(OUT))"
	cp "$(abspath $(CACHE))/manifest.json" "$(abspath $(OUT))/"
train:
	cd ../dev && $(GPU) stream_train.py $(DEST) $(GPU_DATA) --parent "$(abspath $(PARENT))"
evaluate:
	cd ../dev && $(GPU) stream_eval.py $(DEST) $(GPU_DATA)
score:
	cd ../dev && $(CPU) stream_scores.py $(DEST)
live:
	cd ../dev && $(CPU) stream_live.py $(DEST) --cache "$(abspath $(CACHE))"
check:
	cd ../dev && $(CPU) stream_audit.py $(DEST) --source "$(abspath $(SOURCE))"
	cd ../dev && $(CPU) stream_checks.py $(DEST) $(DATASETS) --vision "$(abspath $(VISION))"
media:
	cd ../dev && $(CPU) stream_media.py $(DEST)
run: cache train evaluate score live check media
