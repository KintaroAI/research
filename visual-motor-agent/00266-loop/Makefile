# Task 00281. Use an empty OUT and a new local CACHE (about 8 GiB).
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00266
CACHE ?= $(OUT)/features
VISION ?= $(DATA)/exp_00222
PARENT ?= $(DATA)/exp_00263
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DIRS = --cache "$(abspath $(CACHE))" --vision "$(abspath $(VISION))"
SOURCE = --parent "$(abspath $(PARENT))"
DEST = --out "$(abspath $(OUT))"
.NOTPARALLEL:
.PHONY: test cache calibrate continue evaluate score check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_loop_*.py
cache:
	cd ../dev && $(GPU) loop_cache.py $(DIRS) $(SOURCE)
	mkdir -p "$(abspath $(OUT))"
	cp "$(abspath $(CACHE))/manifest.json" "$(abspath $(OUT))/"
calibrate:
	cd ../dev && $(GPU) loop_train.py $(DEST) $(DIRS) --stage calibrate
continue:
	cd ../dev && $(GPU) loop_train.py $(DEST) $(DIRS) --stage continue
evaluate:
	cd ../dev && $(GPU) loop_eval.py $(DEST) $(DIRS)
score:
	cd ../dev && $(CPU) loop_scores.py $(DEST)
check:
	cd ../dev && $(CPU) loop_audit.py $(DEST)
	cd ../dev && $(CPU) loop_checks.py $(DEST)
media:
	cd ../dev && $(CPU) loop_media.py $(DEST)
run: cache calibrate continue evaluate score check media
