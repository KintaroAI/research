# Task 00279. Read-only analysis. Use an empty output directory.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00264
VISION ?= $(DATA)/exp_00222
PARENT ?= $(DATA)/exp_00263
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
DEST = --out "$(abspath $(OUT))"
.NOTPARALLEL:
.PHONY: test probe media
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_routing_probe.py tests/test_routing_display.py tests/test_joint_scores.py tests/test_joint_check.py tests/test_cross_*.py
probe:
	cd ../dev && $(GPU) routing_probe.py $(DEST) --vision "$(abspath $(VISION))" --parent "$(abspath $(PARENT))"
media:
	cd ../dev && $(CPU) routing_display.py $(DEST)
