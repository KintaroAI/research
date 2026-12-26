# Task 00467. Paired moves and states.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00452
VISION ?= $(DATA)/exp_00451
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
CHECK = $(if $(TICK),--tick $(TICK))
.PHONY: test train eval audit verify contacts replay media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_paired*.py tests/test_pairadapt*.py tests/test_mazecursor*.py tests/test_salience*.py tests/test_eight*.py
train:
	cd "$(DEV)" && $(GPU) paired_train.py $(MODEL)
eval:
	cd "$(DEV)" && $(GPU) paired_eval.py $(MODEL) $(CHECK)
audit:
	cd "$(DEV)" && $(CPU) paired_check.py audit $(BASE)
verify:
	cd "$(DEV)" && $(CPU) paired_verify.py $(MODEL) $(CHECK)
	cd "$(DEV)" && $(CPU) paired_response.py $(BASE) $(CHECK)
	cd "$(DEV)" && $(CPU) paired_contrast.py $(BASE) $(CHECK)
contacts:
	cd "$(DEV)" && $(CPU) paired_contacts.py $(BASE)
replay:
	cd "$(DEV)" && $(GPU) paired_check.py replay $(MODEL)
media:
	cd "$(DEV)" && $(CPU) paired_media.py $(BASE)
run:
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) audit
	$(MAKE) verify
	$(MAKE) contacts
	$(MAKE) media
