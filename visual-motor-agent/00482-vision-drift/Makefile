# Task 00497. Frozen inference only, using the vm241 and vm437 archives.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00482
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --data "$(abspath $(DATA))"
.PHONY: test eval score verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_vision_drift.py
eval:
	cd "$(DEV)" && $(GPU) vision_drift.py $(BASE)
score:
	cd "$(DEV)" && $(CPU) vision_drift_score.py $(BASE)
verify:
	cd "$(DEV)" && $(CPU) vision_drift_verify.py $(BASE)
media:
	cd "$(DEV)" && $(CPU) vision_drift_media.py --out "$(abspath $(OUT))"
run:
	$(MAKE) eval
	$(MAKE) score
	$(MAKE) verify
	$(MAKE) media
