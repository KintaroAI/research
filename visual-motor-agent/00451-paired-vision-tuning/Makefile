# Task 00466. Paired vision tuning.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00451
VISION ?= $(DATA)/exp_00444
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASELINE ?= $(DATA)/exp_00450
BASE = --out "$(abspath $(OUT))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
REF = --baseline "$(abspath $(BASELINE))"
.PHONY: test train eval verify media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_pairadapt*.py tests/test_pairedvision*.py tests/test_movingboard*.py tests/test_mazecursor*.py tests/test_passdepth*.py tests/test_boardvision*.py
train:
	cd "$(DEV)" && $(GPU) pairadapt.py $(MODEL)
eval:
	cd "$(DEV)" && $(GPU) pairadapt_eval.py $(MODEL) $(REF)
verify:
	cd "$(DEV)" && $(CPU) pairadapt_verify.py $(MODEL) $(REF)
media:
	cd "$(DEV)" && $(CPU) pairadapt_media.py $(BASE) $(REF)
run:
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) verify
	$(MAKE) media
