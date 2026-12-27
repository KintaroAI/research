# Task 00498. Two slower Clean continuations with frozen forecast probes.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00483
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --data "$(abspath $(DATA))"
.PHONY: test train score verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_slow_vision.py
train:
	cd "$(DEV)" && $(GPU) slow_vision.py $(BASE)
score:
	cd "$(DEV)" && $(CPU) slow_vision_score.py $(BASE)
verify:
	cd "$(DEV)" && $(CPU) slow_vision_verify.py $(BASE)
media:
	cd "$(DEV)" && $(CPU) slow_vision_media.py --out "$(abspath $(OUT))"
run:
	$(MAKE) train
	$(MAKE) score
	$(MAKE) verify
	$(MAKE) media
