# Task 00453. Feed four decoded game frames back unchanged for 1,000 round trips.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00438
PARENT ?= $(DATA)/exp_00437
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --parent "$(abspath $(PARENT))"
.PHONY: test eval objects scores verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_visionloop*.py tests/test_boardvision*.py
eval:
	cd "$(DEV)" && $(GPU) visionloop.py $(BASE)
objects scores verify media:
	cd "$(DEV)" && $(CPU) visionloop_$@.py $(BASE)
run:
	$(MAKE) eval
	$(MAKE) scores
	$(MAKE) objects
	$(MAKE) verify
	$(MAKE) media
