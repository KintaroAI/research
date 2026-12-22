# Task 00294. Use an empty output directory and the vm-00250 archive.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00279
VISION ?= $(DATA)/exp_00222
SOURCE ?= $(DATA)/exp_00250
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))" --source "$(abspath $(SOURCE))"

.NOTPARALLEL:
.PHONY: test record scores check media run
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_suffix_*.py tests/test_joint_*.py tests/test_cross_*.py tests/test_routing_probe.py tests/test_shared_vision.py
record:
	cd ../dev && $(GPU) suffix_model.py $(DEST) --vision "$(abspath $(VISION))"
scores:
	cd ../dev && $(CPU) suffix_scores.py $(DEST)
check:
	cd ../dev && $(GPU) suffix_check.py $(DEST) --vision "$(abspath $(VISION))"
media:
	cd ../dev && $(CPU) suffix_media.py $(DEST)
run: record scores check media
