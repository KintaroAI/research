# Task 00450. One 500k continuation at double depth.
DEV ?= ../dev
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00435
PARENT ?= $(DATA)/exp_00432
VISION ?= $(DATA)/exp_00222
CARD ?= 0
PYTHON ?= ./venv/bin/python
TORCH ?= $(HOME)/venvs/vm-gpu/bin/python
CPU = env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) -Bu
GPU = env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(CARD) CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(TORCH) -Bu
BASE = --out "$(abspath $(OUT))" --parent "$(abspath $(PARENT))"
MODEL = $(BASE) --vision "$(abspath $(VISION))"
.PHONY: prepare test train eval verify audit scores media run
test:
	cd "$(DEV)" && $(CPU) -m pytest -q -p no:cacheprovider tests/test_cursorgrow*.py tests/test_deepgrowth*.py tests/test_cursorstretch*.py tests/test_cursorcold*.py tests/test_cursorpractice*.py tests/test_cursorteach*.py tests/test_cursorblock*.py tests/test_square*.py tests/test_salience*.py
prepare:
	cd "$(DEV)" && $(CPU) cursorgrow_examples.py $(BASE)
train:
	cd "$(DEV)" && $(GPU) cursorgrow_train.py $(MODEL)
eval:
	cd "$(DEV)" && $(GPU) cursorgrow_eval.py $(MODEL) $(FOLLOW)
verify audit:
	cd "$(DEV)" && $(if $(filter audit,$@),$(GPU),$(CPU)) cursorgrow_verify.py $(MODEL) $(if $(filter audit,$@),--gpu)
scores media:
	cd "$(DEV)" && $(CPU) cursorgrow_$@.py $(BASE)
run:
	$(MAKE) prepare
	$(MAKE) train
	$(MAKE) eval
	$(MAKE) verify
	$(MAKE) audit
	$(MAKE) scores
	$(MAKE) media
