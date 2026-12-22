# Task 00284. OUT should be empty and CACHE a fresh local path (3.4 GiB).
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00269
CACHE ?= $(OUT)/features
VISION ?= $(DATA)/exp_00222
PARENT ?= $(DATA)/exp_00263
SOURCE ?= $(DATA)/exp_00266
PREVIOUS ?= $(DATA)/exp_00268
PRIOR = --previous "$(abspath $(PREVIOUS))"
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
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_start_*.py
cache:
	cd ../dev && $(GPU) reserve_cache.py $(GPU_DATA) --parent "$(abspath $(PARENT))"
	mkdir -p "$(abspath $(OUT))"
	cp "$(abspath $(CACHE))/manifest.json" "$(abspath $(OUT))/"
train:
	cd ../dev && $(GPU) start_train.py $(DEST) $(GPU_DATA)
evaluate:
	cd ../dev && $(GPU) start_eval.py $(DEST) $(GPU_DATA) $(PRIOR)
score:
	cd ../dev && $(CPU) start_scores.py $(DEST)
probe:
	cd ../dev && $(CPU) start_probe.py $(DEST) $(DATASETS) $(PRIOR)
check:
	cd ../dev && $(CPU) start_audit.py $(DEST) --source "$(abspath $(SOURCE))" $(PRIOR)
	cd ../dev && $(CPU) start_checks.py $(DEST) $(DATASETS) $(PRIOR) --vision "$(abspath $(VISION))"
media:
	cd ../dev && $(CPU) start_media.py $(DEST)
run: cache train evaluate score probe check media
