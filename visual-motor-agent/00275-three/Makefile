# Task 00290. OUT should be empty and CACHE a fresh local path (9 GiB).
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00275
CACHE ?= $(OUT)/features
VISION ?= $(DATA)/exp_00222
PARENT ?= $(DATA)/exp_00263
SOURCE ?= $(DATA)/exp_00266
PREVIOUS ?= $(DATA)/exp_00271
REFERENCE ?= $(DATA)/exp_00273
PRIOR ?= $(DATA)/exp_00274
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
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_three_*.py tests/test_band_*.py tests/test_bursts_*.py tests/test_confirm_*.py tests/test_hidden_model.py tests/test_stream_model.py tests/test_stream_data.py
cache:
	cd ../dev && $(GPU) band_data.py $(GPU_DATA) --parent "$(abspath $(PARENT))" --previous "$(abspath $(PREVIOUS))"
	mkdir -p "$(abspath $(OUT))"
	cp "$(abspath $(CACHE))/manifest.json" "$(abspath $(OUT))/"
	cp "$(abspath $(CACHE))/band.npz" "$(abspath $(OUT))/"
train:
	cd ../dev && $(GPU) band_run.py $(DEST) train $(GPU_DATA) --wins 3
evaluate:
	cd ../dev && $(GPU) band_run.py $(DEST) evaluate $(GPU_DATA) --wins 3
score:
	cd ../dev && $(CPU) band_run.py $(DEST) score
live:
	cd ../dev && $(CPU) band_live.py $(DEST) --cache "$(abspath $(CACHE))" --wins 3 --prior "$(abspath $(PRIOR))"
check:
	cd ../dev && $(CPU) band_audit.py $(DEST) --source "$(abspath $(SOURCE))" --previous "$(abspath $(PREVIOUS))" --reference "$(abspath $(REFERENCE))" --wins 3 --prior "$(abspath $(PRIOR))"
	cd ../dev && $(CPU) band_checks.py $(DEST) $(DATASETS) --vision "$(abspath $(VISION))" --previous "$(abspath $(PREVIOUS))" --reference "$(abspath $(REFERENCE))" --wins 3 --prior "$(abspath $(PRIOR))"
media:
	cd ../dev && $(CPU) three_media.py $(DEST) --prior "$(abspath $(PRIOR))"
run: cache train evaluate score live check media
