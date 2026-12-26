# Task 00487. Does visual distance indicate route progress?
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00472
VISION ?= $(DATA)/exp_00451
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --vision "$(abspath $(VISION))"
.PHONY: test eval verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_nav*.py tests/test_paired*.py tests/test_mazecursor*.py
eval:
	cd "$(DEV)" && $(GPU) navprobe.py $(BASE)
verify:
	cd "$(DEV)" && $(CPU) navprobe_verify.py $(BASE)
media:
	cd "$(DEV)" && $(CPU) navprobe_media.py --out "$(abspath $(OUT))"
run:
	$(MAKE) eval
	$(MAKE) verify
	$(MAKE) media
