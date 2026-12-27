# Task 00499. Frozen visual choice using only the last four observations.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00484
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --data "$(abspath $(DATA))"
.PHONY: test route score verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_visual_choice.py
route:
	cd "$(DEV)" && $(GPU) visual_choice.py $(BASE)
score:
	cd "$(DEV)" && $(CPU) visual_choice_score.py $(BASE)
verify:
	cd "$(DEV)" && $(CPU) visual_choice_verify.py $(BASE)
media:
	cd "$(DEV)" && $(CPU) visual_choice_media.py --out "$(abspath $(OUT))"
run:
	$(MAKE) route
	$(MAKE) score
	$(MAKE) verify
	$(MAKE) media
