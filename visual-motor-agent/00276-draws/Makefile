# Task 00291. Use a fresh local OUT and CACHE for every reproduction.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00276
CACHE ?= $(OUT)/features
VISION ?= $(DATA)/exp_00222
PARENT ?= $(DATA)/exp_00263
SOURCE ?= $(DATA)/exp_00266
PREVIOUS ?= $(DATA)/exp_00271
PRIOR ?= $(DATA)/exp_00274
REFERENCE ?= $(DATA)/exp_00275
CARD ?= 0
WORKERS ?= 24
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
FEATURES = --cache "$(abspath $(CACHE))" --vision "$(abspath $(VISION))" --source "$(abspath $(SOURCE))"
DEST = --out "$(abspath $(OUT))"
REF = --reference "$(abspath $(REFERENCE))"

.NOTPARALLEL:
.PHONY: test cache record inputs draws stats check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_draws_*.py tests/test_three_*.py tests/test_band_*.py tests/test_bursts_*.py tests/test_confirm_*.py tests/test_hidden_model.py tests/test_stream_model.py tests/test_stream_data.py
cache:
	cd ../dev && $(GPU) bursts_data.py $(FEATURES) --parent "$(abspath $(PARENT))" --previous "$(abspath $(PREVIOUS))"
	mkdir -p "$(abspath $(OUT))"
	cp "$(abspath $(CACHE))/manifest.json" "$(abspath $(OUT))/"
record:
	cd ../dev && $(GPU) draws_record.py $(FEATURES) $(DEST) $(REF)
inputs:
	cd ../dev && $(CPU) draws_inputs.py $(DEST) --cache "$(abspath $(CACHE))"
draws:
	cd ../dev && $(CPU) draws_run.py $(DEST) $(REF) --prior "$(abspath $(PRIOR))" --workers $(WORKERS)
stats:
	cd ../dev && $(CPU) draws_stats.py $(DEST)
check:
	cd ../dev && $(CPU) draws_check.py $(DEST) $(REF)
media:
	cd ../dev && $(CPU) draws_media.py $(DEST) $(REF)
run: cache record inputs draws stats check media
